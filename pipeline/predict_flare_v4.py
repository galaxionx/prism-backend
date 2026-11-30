"""
Operational Solar Flare Inference Pipeline (v4.0.1 GOES-XRS + Vision v3 Monotone Residual)
- Worker mode runs sdo_flare_vision_v3.keras (disk_224 + top3_ar_64) + 14x57 Tier-1 TCN/LGBM/LR + Tier-2 monotone residual.
- Render PRISM_API_ONLY=true fast-ingest refreshes pure-NumPy Tier-1 LR + cached SDO scalars with zero TF/LGBM.
- Falls back cleanly to v2.5 (predict_flare_cnn) when PRISM_FLARE_MODEL_VERSION=v2_5 or v4.0 artifacts are absent.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

from pipeline import predict_flare_cnn
from pipeline.model_loader import ensure_artifact, get_flare_model_version

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"
SDO_DIR = RAW_DIR / "sdo"
MODELS_DIR = BASE_DIR / "models"

OUTPUT_FILE = DATA_DIR / "solar_flare_forecast.csv"
DETAILS_FILE = DATA_DIR / "solar_flare_details.json"

_YY, _XX = np.mgrid[0:256, 0:256]
_DIST_R = np.sqrt((_XX - 127.5) ** 2 + (_YY - 127.5) ** 2)
DISK_MASK_256 = _DIST_R <= 101.0
EAST_MASK_256 = DISK_MASK_256 & (_XX < 127.5)
WEST_MASK_256 = DISK_MASK_256 & (_XX >= 127.5)

MAG_RANK_LABELS = {
    0: "Quiet",
    1: "Alpha",
    2: "Beta",
    3: "Beta-Gamma",
    4: "Delta",
    5: "Beta-Gamma-Delta",
}

_META_V4: dict | None = None
_META_V4_DIR: Path | None = None
_WORKER_V4: dict | None = None
_WORKER_V4_DIR: Path | None = None


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    arr = 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))
    return float(arr) if np.ndim(x) == 0 else arr


def prob_to_logit(p: float) -> float:
    p_c = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(np.log(p_c / (1.0 - p_c)))


def _gaussian_blur_2d(arr: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    try:
        from scipy import ndimage
        return ndimage.gaussian_filter(arr, sigma=sigma)
    except ImportError:
        radius = int(math.ceil(4.0 * sigma))
        x = np.arange(-radius, radius + 1, dtype=np.float32)
        k = np.exp(-0.5 * (x / sigma) ** 2)
        k /= k.sum()
        tmp = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, arr)
        return np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, tmp)


def _sobel_mag_2d(arr: np.ndarray) -> np.ndarray:
    try:
        from scipy import ndimage
        return np.hypot(ndimage.sobel(arr, axis=1), ndimage.sobel(arr, axis=0))
    except ImportError:
        gx = np.zeros_like(arr, dtype=np.float32)
        gy = np.zeros_like(arr, dtype=np.float32)
        gx[:, 1:-1] = arr[:, 2:] - arr[:, :-2]
        gy[1:-1, :] = arr[2:, :] - arr[:-2, :]
        return np.hypot(gx, gy)


def extract_top_k_ar_crops(
    rgb_u8: np.ndarray,
    k: int = 3,
    crop_size: int = 64,
    nms_radius: int = 26,
) -> tuple[np.ndarray, list[float], list[float]]:
    """Extracts Top-k Active Region 64x64 crops using flux-gated NMS matching v3 training."""
    r = rgb_u8[:, :, 0].astype(np.float32) / 255.0
    g = rgb_u8[:, :, 1].astype(np.float32) / 255.0
    b = rgb_u8[:, :, 2].astype(np.float32) / 255.0
    pil_clean = b * (g >= 0.25)
    score = (0.50 * g + 0.30 * r + 0.20 * pil_clean) * DISK_MASK_256
    work = _gaussian_blur_2d(score, sigma=4.0).copy()

    half = crop_size // 2
    padded = np.pad(rgb_u8, ((half, half), (half, half), (0, 0)), mode="constant")
    crops, peak_vals, peak_xs = [], [], []
    for _ in range(k):
        cy, cx = divmod(int(np.argmax(work)), 256)
        peak_vals.append(float(max(0.0, work[cy, cx])))
        peak_xs.append(float((cx - 127.5) / 101.0))
        crops.append(padded[cy : cy + crop_size, cx : cx + crop_size, :])
        y0, y1 = max(0, cy - nms_radius), min(256, cy + nms_radius + 1)
        x0, x1 = max(0, cx - nms_radius), min(256, cx + nms_radius + 1)
        work[y0:y1, x0:x1] = -1.0
    return np.stack(crops, axis=0), peak_vals, peak_xs


def compute_v3_image_features(
    rgb_u8: np.ndarray,
    peak_vals: list[float],
    peak_xs: list[float],
) -> dict[str, float]:
    """Computes flux-gated solar disk magnetic scalars (eliminates v2.5 pil_max saturation)."""
    r_u8 = rgb_u8[:, :, 0].astype(np.float32)
    g_u8 = rgb_u8[:, :, 1].astype(np.float32)
    b_u8 = rgb_u8[:, :, 2].astype(np.float32)
    r, g, b = r_u8 / 255.0, g_u8 / 255.0, b_u8 / 255.0

    pil_clean = b * (g >= 0.25)
    pil_core = b * (g >= 0.40)
    grad_b = _sobel_mag_2d(g) * DISK_MASK_256
    coloc = (r * g) * DISK_MASK_256

    east_bz, west_bz = float(g[EAST_MASK_256].sum()), float(g[WEST_MASK_256].sum())
    ew_bz_ratio = (east_bz - west_bz) / (east_bz + west_bz + 1e-5)

    return {
        "euv_p99": float(np.quantile(r, 0.99)),
        "euv_p995": float(np.quantile(r, 0.995)),
        "euv_bright_area": float((r_u8 > 180.0).mean()),
        "bz_sum_log": float(np.log1p(g_u8.sum())),
        "bz_p995": float(np.quantile(g, 0.995)),
        "bz_p999": float(np.quantile(g, 0.999)),
        "bz_strong_area": float((g_u8 > 90.0).mean()),
        "bz_extreme_area": float((g_u8 > 150.0).mean()),
        "pil_clean_sum_log": float(np.log1p((pil_clean * 255.0).sum())),
        "pil_clean_p995": float(np.quantile(pil_clean[DISK_MASK_256], 0.995)),
        "pil_clean_area": float((pil_clean[DISK_MASK_256] > 0.50).mean()),
        "pil_core_area": float((pil_core[DISK_MASK_256] > 0.70).mean()),
        "grad_bz_p995": float(np.quantile(grad_b[DISK_MASK_256], 0.995)),
        "coloc_p995": float(np.quantile(coloc[DISK_MASK_256], 0.995)),
        "ar1_score": float(peak_vals[0]),
        "ar2_score": float(peak_vals[1]),
        "ar_top3_sum": float(sum(peak_vals)),
        "ar1_x_ew": float(peak_xs[0]),
        "ew_bz_asym": float(ew_bz_ratio),
    }


def xrsb_log_to_class(log_b: float) -> str:
    """Formats log10(XRS-B W/m^2) background floor as A/B/C/M/X class."""
    flux = 10.0 ** float(np.clip(log_b, -9.0, -2.0))
    if flux >= 1e-4:
        return f"X{flux / 1e-4:.1f}"
    if flux >= 1e-5:
        return f"M{flux / 1e-5:.1f}"
    if flux >= 1e-6:
        return f"C{flux / 1e-6:.1f}"
    if flux >= 1e-7:
        return f"B{flux / 1e-7:.1f}"
    return f"A{max(1.0, flux / 1e-8):.1f}"


def load_v4_meta(models_dir: Path = MODELS_DIR) -> dict:
    """Loads pure-JSON sdo_flare_meta_v4_0.json without importing TF/LightGBM/sklearn."""
    global _META_V4, _META_V4_DIR
    if _META_V4 is not None and _META_V4_DIR == models_dir:
        return _META_V4
    path = ensure_artifact("sdo_flare_meta_v4_0.json", models_dir=models_dir)
    meta = json.loads(path.read_text(encoding="utf-8"))
    _META_V4 = meta
    _META_V4_DIR = models_dir
    return meta


def load_v4_worker_models(models_dir: Path = MODELS_DIR) -> dict:
    """Lazily loads Vision v3, Tier-1 TCN-BiGRU, and Tier-1 LightGBM boosters (ML worker only)."""
    global _WORKER_V4, _WORKER_V4_DIR
    if _WORKER_V4 is not None and _WORKER_V4_DIR == models_dir:
        return _WORKER_V4

    vis_path = ensure_artifact("sdo_flare_vision_v3.keras", models_dir=models_dir)
    tcn_path = ensure_artifact("tcn_flare_t1_v4_0.keras", models_dir=models_dir)
    lgb_mx_path = ensure_artifact("lgbm_flare_t1_mx_v4_0.txt", models_dir=models_dir)
    lgb_x_path = ensure_artifact("lgbm_flare_t1_x_v4_0.txt", models_dir=models_dir)

    import lightgbm as lgb
    import tensorflow as tf

    loaded = {
        "vision_v3": tf.keras.models.load_model(vis_path, compile=False),
        "tcn_t1": tf.keras.models.load_model(tcn_path, compile=False),
        "lgb_mx": lgb.Booster(model_file=str(lgb_mx_path)),
        "lgb_x": lgb.Booster(model_file=str(lgb_x_path)),
    }
    _WORKER_V4 = loaded
    _WORKER_V4_DIR = models_dir
    return loaded


def _build_srs_daily_table(srs_df: pd.DataFrame | None, min_date: str, max_date: str) -> pd.DataFrame:
    dates = pd.date_range(min_date, max_date, freq="1D").strftime("%Y-%m-%d")
    daily = pd.DataFrame({"date": dates})
    expected_num = [
        "srs_n_regions",
        "srs_total_area",
        "srs_max_area",
        "srs_total_spots",
        "srs_max_mcintosh",
        "srs_n_beta_gamma",
        "srs_n_delta",
        "srs_n_bgd",
        "srs_max_mag_rank",
        "srs_ew_area_asym",
    ]
    if srs_df is not None and not srs_df.empty and "date" in srs_df.columns:
        sd = srs_df.copy()
        sd["date"] = sd["date"].astype(str).str[:10]
        sd = sd.sort_values("date").drop_duplicates(subset=["date"], keep="last")
        daily = daily.merge(sd, on="date", how="left")
    for c in expected_num:
        if c not in daily.columns:
            daily[c] = 0.0
        daily[c] = pd.to_numeric(daily[c], errors="coerce").ffill(limit=2).fillna(0.0)

    daily["srs_area_log"] = np.log1p(daily["srs_total_area"].clip(lower=0.0))
    daily["srs_max_area_log"] = np.log1p(daily["srs_max_area"].clip(lower=0.0))
    daily["srs_spots_log"] = np.log1p(daily["srs_total_spots"].clip(lower=0.0))
    daily["srs_area_delta_24h"] = daily["srs_area_log"].diff(1).fillna(0.0)
    daily["srs_area_delta_72h"] = daily["srs_area_log"].diff(3).fillna(0.0)
    daily["srs_delta_3d_max"] = daily["srs_n_delta"].rolling(3, min_periods=1).max()
    daily["carr27_area_log"] = daily["srs_area_log"].shift(27).fillna(0.0)
    daily["carr27_n_delta"] = daily["srs_n_delta"].shift(27).fillna(0.0)
    return daily.set_index("date")


def build_t1_sequence_14x57(
    anchor_utc: pd.Timestamp,
    xrs_df: pd.DataFrame | None,
    flares_df: pd.DataFrame | None,
    srs_df: pd.DataFrame | None,
    t1_contract: dict,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Builds causal 14x57 (14 steps x 12h = 7d) raw & scaled Tier-1 tensors."""
    feature_order: list[str] = list(t1_contract["feature_order"])
    seq_steps = int(t1_contract.get("seq_steps", 14))
    anchor_hr = pd.Timestamp(anchor_utc).tz_convert("UTC").floor("1h")
    grid_12h = pd.date_range(end=anchor_hr, periods=seq_steps, freq="12h", tz="UTC")

    # 1) Hourly GOES XRS frame spanning [grid_12h[0] - 168h .. anchor_hr]
    xrs_start = grid_12h[0] - pd.Timedelta(hours=170)
    hr_idx = pd.date_range(start=xrs_start, end=anchor_hr, freq="1h", tz="UTC")
    x_defaults = {
        "xrsb_p10": -7.0,
        "xrsb_med": -6.9,
        "xrsb_max": -6.5,
        "xrsb_std": 0.05,
        "xrsa_med": -7.8,
        "xrsa_max": -7.5,
        "hard_med": -0.9,
        "hard_p90": -0.8,
    }
    xh = pd.DataFrame(index=hr_idx)
    if xrs_df is not None and not xrs_df.empty and "time" in xrs_df.columns:
        xw = xrs_df.copy()
        xw["time"] = pd.to_datetime(xw["time"], utc=True, errors="coerce")
        xw = xw.dropna(subset=["time"]).sort_values("time").drop_duplicates("time", keep="last").set_index("time")
    else:
        xw = pd.DataFrame()

    for c, dval in x_defaults.items():
        if not xw.empty and c in xw.columns:
            s = pd.to_numeric(xw[c], errors="coerce").reindex(hr_idx)
            xh[c] = s.interpolate(limit=6).ffill().bfill().fillna(dval)
        else:
            xh[c] = dval

    xs = xh.shift(1).bfill()
    xf = pd.DataFrame(index=hr_idx)
    xf["xrsb_bg_6h"] = xs["xrsb_p10"].rolling(6, min_periods=1).quantile(0.15)
    xf["xrsb_bg_24h"] = xs["xrsb_p10"].rolling(24, min_periods=1).quantile(0.15)
    xf["xrsb_bg_72h"] = xs["xrsb_p10"].rolling(72, min_periods=1).quantile(0.15)
    xf["xrsb_bg_168h"] = xs["xrsb_p10"].rolling(168, min_periods=1).quantile(0.15)
    xf["xrsb_bg_slope_24h"] = xf["xrsb_bg_6h"] - xf["xrsb_bg_24h"]
    xf["xrsb_bg_slope_72h"] = xf["xrsb_bg_24h"] - xf["xrsb_bg_72h"]
    xf["xrsb_med_6h"] = xs["xrsb_med"].rolling(6, min_periods=1).median()
    xf["xrsb_max_6h"] = xs["xrsb_max"].rolling(6, min_periods=1).max()
    xf["xrsb_max_24h"] = xs["xrsb_max"].rolling(24, min_periods=1).max()
    xf["xrsb_max_72h"] = xs["xrsb_max"].rolling(72, min_periods=1).max()
    xf["xrsb_spike_6h"] = xf["xrsb_max_6h"] - xf["xrsb_bg_24h"]
    xf["xrsb_spike_24h"] = xf["xrsb_max_24h"] - xf["xrsb_bg_72h"]
    xf["xrsb_vol_6h"] = xs["xrsb_std"].rolling(6, min_periods=1).mean()
    xf["xrsb_vol_24h"] = xs["xrsb_std"].rolling(24, min_periods=1).mean()
    xf["xrsa_med_6h"] = xs["xrsa_med"].rolling(6, min_periods=1).median()
    xf["xrsa_max_6h"] = xs["xrsa_max"].rolling(6, min_periods=1).max()
    xf["xrsa_max_24h"] = xs["xrsa_max"].rolling(24, min_periods=1).max()
    xf["hard_med_6h"] = xs["hard_med"].rolling(6, min_periods=1).median()
    xf["hard_p90_6h"] = xs["hard_p90"].rolling(6, min_periods=1).max()
    xf["hard_p90_24h"] = xs["hard_p90"].rolling(24, min_periods=1).quantile(0.90)
    xf["hard_slope_24h"] = xf["hard_med_6h"] - xs["hard_med"].rolling(24, min_periods=1).median()

    # 2) Daily SRS Lookup spanning [grid_12h[0] - 30d .. anchor_hr]
    min_srs_date = (grid_12h[0] - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    max_srs_date = anchor_hr.strftime("%Y-%m-%d")
    daily_srs = _build_srs_daily_table(srs_df, min_srs_date, max_srs_date)

    # 3) Parsed Flares Array (< step_ts, causal)
    ev_ts = np.array([], dtype="datetime64[s]")
    ev_score = np.array([], dtype=np.float64)
    ev_records: list[dict] = []
    if flares_df is not None and not flares_df.empty and "beginTime" in flares_df.columns:
        fl = flares_df.copy()
        fl["_ts"] = pd.to_datetime(fl["beginTime"], utc=True, errors="coerce")
        fl["score"] = pd.to_numeric(fl["score"], errors="coerce")
        fl = fl.dropna(subset=["_ts", "score"]).sort_values("_ts")
        if not fl.empty:
            ev_ts = fl["_ts"].dt.tz_localize(None).to_numpy(dtype="datetime64[s]")
            ev_score = fl["score"].to_numpy(dtype=np.float64)
            # Collect recent 7d M/X flares for /api/flare/details recent_events drawer
            past_7d = fl[
                (fl["_ts"] <= anchor_hr)
                & (fl["_ts"] > anchor_hr - pd.Timedelta(hours=168))
                & (fl["score"] >= 2.0)
            ]
            for _, ev in past_7d.tail(20).iloc[::-1].iterrows():
                cls_str = str(ev.get("classType") or ev.get("cls") or "M1.0")
                ev_records.append({
                    "begin_time": ev["_ts"].isoformat(),
                    "class_type": cls_str,
                    "is_x": bool(int(ev.get("is_x") or (1 if ev["score"] >= 3.0 else 0))),
                    "score": round(float(ev["score"]), 3),
                })

    ev_is_c = (ev_score >= 1.0) & (ev_score < 2.0)
    ev_is_mx = ev_score >= 2.0
    ev_is_x = ev_score >= 3.0

    raw_rows = []
    latest_mx_24h = 0
    latest_mx_72h = 0
    latest_srs_rank = 0
    for step_idx, ts in enumerate(grid_12h):
        srs_date = (
            (ts - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            if ts.hour == 0
            else ts.strftime("%Y-%m-%d")
        )
        srs_row = daily_srs.loc[srs_date] if srs_date in daily_srs.index else daily_srs.iloc[-1]
        xrs_row = xf.loc[ts]

        row_dict: dict[str, float] = {c: float(srs_row[c]) for c in daily_srs.columns}
        for c in xf.columns:
            row_dict[c] = float(xrs_row[c])

        ts_np = ts.tz_localize(None).to_datetime64().astype("datetime64[s]")
        c_lo = ts_np - np.timedelta64(27 * 24 + 36, "h")
        c_hi = ts_np - np.timedelta64(27 * 24 - 36, "h")
        cl = int(np.searchsorted(ev_ts, c_lo, side="left"))
        cr = int(np.searchsorted(ev_ts, c_hi, side="right"))
        c27_mx = float(np.log1p(ev_is_mx[cl:cr].sum())) if cr > cl else 0.0
        c27_en = float(np.log1p(np.sum(10.0 ** ev_score[cl:cr]))) if cr > cl else 0.0

        lo_7d = ts_np - np.timedelta64(168, "h")
        l = int(np.searchsorted(ev_ts, lo_7d, side="left"))
        r = int(np.searchsorted(ev_ts, ts_np, side="left"))

        c_cnt_6 = c_cnt_24 = c_cnt_72 = 0.0
        mx_cnt_6 = mx_cnt_12 = mx_cnt_24 = mx_cnt_72 = mx_cnt_168 = 0.0
        x_cnt_24 = x_cnt_72 = x_cnt_168 = 0.0
        mx_dec_6 = mx_dec_18 = mx_dec_48 = c_dec_12 = 0.0
        en6 = en24 = en72 = 0.0

        if r > l:
            hrs = (ts_np - ev_ts[l:r]).astype("timedelta64[s]").astype(np.float64) / 3600.0
            sw, ic, imx, ix = ev_score[l:r], ev_is_c[l:r], ev_is_mx[l:r], ev_is_x[l:r]
            m6, m12, m24, m72 = hrs <= 6.0, hrs <= 12.0, hrs <= 24.0, hrs <= 72.0

            c_cnt_6 = float(np.log1p((m6 & ic).sum()))
            c_cnt_24 = float(np.log1p((m24 & ic).sum()))
            c_cnt_72 = float(np.log1p((m72 & ic).sum()))
            mx_cnt_6 = float(np.log1p((m6 & imx).sum()))
            mx_cnt_12 = float(np.log1p((m12 & imx).sum()))
            mx_cnt_24 = float(np.log1p((m24 & imx).sum()))
            mx_cnt_72 = float(np.log1p((m72 & imx).sum()))
            mx_cnt_168 = float(np.log1p(imx.sum()))
            x_cnt_24 = float(np.log1p((m24 & ix).sum()))
            x_cnt_72 = float(np.log1p((m72 & ix).sum()))
            x_cnt_168 = float(np.log1p(ix.sum()))

            if step_idx == seq_steps - 1:
                latest_mx_24h = int((m24 & imx).sum())
                latest_mx_72h = int((m72 & imx).sum())

            if imx.any():
                hm = float(hrs[imx].min())
                mx_dec_6 = float(np.exp(-hm / 6.0))
                mx_dec_18 = float(np.exp(-hm / 18.0))
                mx_dec_48 = float(np.exp(-hm / 48.0))
            if ic.any():
                c_dec_12 = float(np.exp(-float(hrs[ic].min()) / 12.0))
            en6 = float(np.log1p(np.sum(10.0 ** sw[m6]))) if m6.any() else 0.0
            en24 = float(np.log1p(np.sum(10.0 ** sw[m24]))) if m24.any() else 0.0
            en72 = float(np.log1p(np.sum(10.0 ** sw[m72]))) if m72.any() else 0.0

        row_dict.update({
            "c_cnt_6h": c_cnt_6,
            "c_cnt_24h": c_cnt_24,
            "c_cnt_72h": c_cnt_72,
            "mx_cnt_6h": mx_cnt_6,
            "mx_cnt_12h": mx_cnt_12,
            "mx_cnt_24h": mx_cnt_24,
            "mx_cnt_72h": mx_cnt_72,
            "mx_cnt_168h": mx_cnt_168,
            "x_cnt_24h": x_cnt_24,
            "x_cnt_72h": x_cnt_72,
            "x_cnt_168h": x_cnt_168,
            "mx_decay_6h": mx_dec_6,
            "mx_decay_18h": mx_dec_18,
            "mx_decay_48h": mx_dec_48,
            "c_decay_12h": c_dec_12,
            "cmx_en_6h": en6,
            "cmx_en_24h": en24,
            "cmx_en_72h": en72,
            "cmx_en_accel": en24 - (en72 / 3.0),
            "carr27_mx_72h": c27_mx,
            "carr27_en_72h": c27_en,
        })
        if step_idx == seq_steps - 1:
            latest_srs_rank = int(round(float(srs_row["srs_max_mag_rank"])))
        raw_rows.append([row_dict[c] for c in feature_order])

    raw_14x57 = np.array(raw_rows, dtype=np.float32)
    t1_mean = np.array(t1_contract["scaler_mean"], dtype=np.float32)
    t1_scale = np.array(t1_contract["scaler_scale"], dtype=np.float32)
    clip_lo, clip_hi = t1_contract.get("clip_range", [-12.0, 12.0])
    scaled_14x57 = np.clip((raw_14x57 - t1_mean) / t1_scale, clip_lo, clip_hi).astype(np.float32)

    context = {
        "mx_flares_24h": latest_mx_24h,
        "mx_flares_72h": latest_mx_72h,
        "xrsb_bg_6h": float(xf.loc[grid_12h[-1], "xrsb_bg_6h"]),
        "xrs_hardness_ratio": float(xf.loc[grid_12h[-1], "hard_med_6h"]),
        "srs_max_mag_class": MAG_RANK_LABELS.get(latest_srs_rank, "Quiet"),
        "recent_events": ev_records,
        "latest_features": dict(zip(feature_order, raw_14x57[-1].tolist())),
        "latest_scaled": dict(zip(feature_order, scaled_14x57[-1].tolist())),
    }
    return raw_14x57, scaled_14x57, context


def apply_monotone_t2(
    t1_logit: float,
    sdo_feats: dict[str, float] | None,
    t2_cfg: dict,
) -> float:
    """Evaluates monotone anchored SDO residual; falls back safely to Tier-1 if SDO is None."""
    order: list[str] = list(t2_cfg["sdo_feature_order"])
    w = np.array(t2_cfg["sdo_coef"], dtype=np.float64)
    if sdo_feats is None or any(k not in sdo_feats for k in order):
        sz = np.zeros(len(order), dtype=np.float64)
    else:
        vec = np.array([float(sdo_feats[k]) for k in order], dtype=np.float64)
        mu = np.array(t2_cfg["sdo_scaler_mean"], dtype=np.float64)
        sc = np.array(t2_cfg["sdo_scaler_scale"], dtype=np.float64)
        sz = (vec - mu) / sc

    z = (
        float(t2_cfg["t1_logit_scale"]) * float(t1_logit)
        + float(t2_cfg["intercept"])
        + float(sz @ w)
        - float(t2_cfg["sample_shift"])
    )
    return float(sigmoid(z))


def classify_v4_risk(mx_prob: float, x_prob: float) -> str:
    if mx_prob >= 0.70 or x_prob >= 0.15:
        return "SEVERE (High M+/X-Class Risk)"
    if mx_prob >= 0.50:
        return "WARNING (M-Class Likely)"
    if x_prob >= 0.05 or mx_prob >= 0.25:
        return "WATCH (Elevated Flare Potential)"
    return "QUIET (Nominal Background)"


def evaluate_flare_v4(
    anchor_utc: pd.Timestamp,
    meta: dict,
    xrs_df: pd.DataFrame | None,
    flares_df: pd.DataFrame | None,
    srs_df: pd.DataFrame | None,
    sdo_feats: dict[str, float] | None = None,
    worker_models: dict | None = None,
    goes_status: str = "OK",
) -> tuple[dict, dict]:
    """Unified evaluator running either Worker (Vision+TCN+LGBM+LR) or API-only (NumPy LR+cached SDO)."""
    t1_cfg = meta["tier1_contract"]
    raw_14x57, scaled_14x57, ctx = build_t1_sequence_14x57(
        anchor_utc,
        xrs_df=xrs_df,
        flares_df=flares_df,
        srs_df=srs_df,
        t1_contract=t1_cfg,
    )

    x_now_z = scaled_14x57[-1].astype(np.float64)
    lr_mx_c = np.array(t1_cfg["lr_mx_coef"], dtype=np.float64)
    lr_x_c = np.array(t1_cfg["lr_x_coef"], dtype=np.float64)
    lr_mx_logit = float(x_now_z @ lr_mx_c + float(t1_cfg["lr_mx_intercept"]))
    lr_x_logit = float(x_now_z @ lr_x_c + float(t1_cfg["lr_x_intercept"]))

    if worker_models is not None:
        tcn_out = worker_models["tcn_t1"].predict(scaled_14x57[None, ...], verbose=0)[0]
        lgb_mx_logit = prob_to_logit(float(worker_models["lgb_mx"].predict(raw_14x57[-1:, :])[0]))
        lgb_x_logit = prob_to_logit(float(worker_models["lgb_x"].predict(raw_14x57[-1:, :])[0]))
        w_mx = np.array(t1_cfg["weights_mx"], dtype=np.float64)
        w_x = np.array(t1_cfg["weights_x"], dtype=np.float64)
        t1_mx_logit = float(np.dot(w_mx, [float(tcn_out[0]), lgb_mx_logit, lr_mx_logit]))
        t1_x_logit = float(np.dot(w_x, [float(tcn_out[1]), lgb_x_logit, lr_x_logit]))
        inference_mode = "ml-worker-v4"
    else:
        t1_mx_logit = lr_mx_logit
        t1_x_logit = lr_x_logit
        inference_mode = "api-only-numpy"

    mx_prob_24h = apply_monotone_t2(t1_mx_logit, sdo_feats, meta["tier2_mx"])
    x_prob_24h = apply_monotone_t2(t1_x_logit, sdo_feats, meta["tier2_x"])
    risk_level = classify_v4_risk(mx_prob_24h, x_prob_24h)
    high_th = 0.50

    vision_mx_logit = float(sdo_feats.get("vision_mx_logit", 0.0)) if sdo_feats else 0.0
    vision_x_logit = float(sdo_feats.get("vision_x_logit", -2.0)) if sdo_feats else -2.0
    cnn_prob = float(sigmoid(vision_mx_logit))

    bz_p995 = float(sdo_feats.get("bz_p995", 0.0)) if sdo_feats else 0.0
    pil_clean_p995 = float(sdo_feats.get("pil_clean_p995", 0.0)) if sdo_feats else 0.0
    pil_core_area = float(sdo_feats.get("pil_core_area", 0.0)) if sdo_feats else 0.0
    model_ver = str(meta.get("version", "v4.0.1-goes-xrs-monotone-sdo-hybrid"))
    xrs_bg_class = xrsb_log_to_class(ctx["xrsb_bg_6h"])

    # Top signed feature contributions from Tier-1 standardized LR linear head
    contrib_pairs = sorted(
        zip(t1_cfg["feature_order"], (x_now_z * lr_mx_c).tolist()),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:10]
    contributions = {k: round(float(v), 4) for k, v in contrib_pairs}

    row_dict = {
        "timestamp": anchor_utc.isoformat(),
        "flare_probability": round(mx_prob_24h, 4),
        "x_prob_24h": round(x_prob_24h, 4),
        "cnn_vision_probability": round(cnn_prob, 4),
        "risk_level": risk_level,
        "high_threshold": high_th,
        "mx_flares_24h": int(ctx["mx_flares_24h"]),
        "mx_flares_72h": int(ctx["mx_flares_72h"]),
        "bz_p995": round(bz_p995, 4),
        "pil_shear_max": round(pil_clean_p995, 4),
        "pil_core_area": round(pil_core_area, 5),
        "pil_clean_p995": round(pil_clean_p995, 4),
        "xrs_background_class": xrs_bg_class,
        "xrs_hardness_ratio": round(float(ctx["xrs_hardness_ratio"]), 4),
        "srs_max_mag_class": ctx["srs_max_mag_class"],
        "goes_feed_status": goes_status,
        "model_version": model_ver,
        "flare_model_version": model_ver,
        "inference_mode": inference_mode,
    }

    physics_out = {k: round(float(v), 5) for k, v in (sdo_feats or {}).items()}
    physics_out["pil_core_area"] = round(pil_core_area, 5)
    physics_out["pil_clean_p995"] = round(pil_clean_p995, 5)
    physics_out["bz_p995"] = round(bz_p995, 5)

    holdout_metrics = dict(meta["tier2_mx"].get("holdout_534_metrics", {}))
    details_payload = {
        **row_dict,
        "holdout_metrics": holdout_metrics,
        "holdout_all_days_mx": t1_cfg.get("holdout_all_days_mx", {}),
        "holdout_all_days_x": t1_cfg.get("holdout_all_days_x", {}),
        "holdout_534_x": meta["tier2_x"].get("holdout_534_metrics", {}),
        "physics": physics_out,
        "persistence": {
            "mx_cnt_24h": float(ctx["mx_flares_24h"]),
            "mx_cnt_72h": float(ctx["mx_flares_72h"]),
            "xrsb_bg_6h": round(float(ctx["xrsb_bg_6h"]), 4),
            "hard_med_6h": round(float(ctx["xrs_hardness_ratio"]), 4),
            "vision_mx_logit": round(vision_mx_logit, 4),
            "vision_x_logit": round(vision_x_logit, 4),
        },
        "contributions": contributions,
        "recent_events": ctx["recent_events"],
    }
    return row_dict, details_payload


def _read_optional_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _write_outputs(row_dict: dict, details_payload: dict, data_dir: Path = DATA_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    out_csv = data_dir / "solar_flare_forecast.csv"
    out_json = data_dir / "solar_flare_details.json"

    tmp_csv = out_csv.with_name(f".{out_csv.name}.tmp")
    pd.DataFrame([row_dict]).to_csv(tmp_csv, index=False)
    tmp_csv.replace(out_csv)

    tmp_json = out_json.with_name(f".{out_json.name}.tmp")
    tmp_json.write_text(json.dumps(details_payload, indent=2), encoding="utf-8")
    tmp_json.replace(out_json)


def refresh_goes_calibration_from_cache(
    data_dir: Path = DATA_DIR,
    raw_dir: Path = RAW_DIR,
    models_dir: Path = MODELS_DIR,
) -> bool:
    """Zero-TF / Zero-LightGBM 2-min fast-ingest refresh using cached SDO scalars + Tier-1 LR."""
    if get_flare_model_version() == "v2_5":
        return predict_flare_cnn.refresh_goes_calibration_from_cache()

    try:
        meta = load_v4_meta(models_dir=models_dir)
    except Exception:
        return predict_flare_cnn.refresh_goes_calibration_from_cache()

    cached_sdo: dict[str, float] | None = None
    details_path = data_dir / "solar_flare_details.json"
    if details_path.exists():
        try:
            prev = json.loads(details_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("physics"), dict):
                cached_sdo = {
                    k: float(v)
                    for k, v in prev["physics"].items()
                    if isinstance(v, (int, float))
                }
        except Exception:
            cached_sdo = None

    xrs_df = _read_optional_csv(raw_dir / "live_xrs_hourly_14d.csv")
    flares_df = _read_optional_csv(raw_dir / "live_flares_30d.csv")
    srs_df = _read_optional_csv(raw_dir / "live_srs_30d.csv")
    goes_status = "OK" if (xrs_df is not None and not xrs_df.empty) else "CACHED_OR_WARMUP"

    now_utc = pd.Timestamp.now(tz="UTC")
    row_dict, details_payload = evaluate_flare_v4(
        now_utc,
        meta=meta,
        xrs_df=xrs_df,
        flares_df=flares_df,
        srs_df=srs_df,
        sdo_feats=cached_sdo,
        worker_models=None,
        goes_status=goes_status,
    )
    _write_outputs(row_dict, details_payload, data_dir=data_dir)
    return True


def main(
    data_dir: Path = DATA_DIR,
    raw_dir: Path = RAW_DIR,
    sdo_dir: Path = SDO_DIR,
    models_dir: Path = MODELS_DIR,
):
    if get_flare_model_version() == "v2_5":
        print("PRISM_FLARE_MODEL_VERSION=v2_5; running legacy v2.5 flare engine.")
        predict_flare_cnn.main()
        return

    try:
        meta = load_v4_meta(models_dir=models_dir)
        worker_models = load_v4_worker_models(models_dir=models_dir)
    except Exception as exc:
        print(f"Warning: Could not load Flare v4.0.1 artifacts ({exc}); falling back to legacy v2.5.")
        predict_flare_cnn.main()
        return

    aia_path = sdo_dir / "latest_aia_193.jpg"
    hmi_path = sdo_dir / "latest_hmi_mag.jpg"
    sdo_feats: dict[str, float] | None = None

    if aia_path.exists() and hmi_path.exists():
        import tensorflow as tf

        rgb_arr = predict_flare_cnn.build_physics_rgb(aia_path, hmi_path)
        phys_png = sdo_dir / "latest_physics_rgb.png"
        tmp_png = phys_png.with_suffix(".png.tmp")
        Image.fromarray(rgb_arr).save(tmp_png, format="PNG")
        tmp_png.replace(phys_png)

        rgb_224 = np.asarray(
            Image.fromarray(rgb_arr).resize((224, 224), Image.BILINEAR),
            dtype=np.uint8,
        )
        ar_crops, peak_vals, peak_xs = extract_top_k_ar_crops(rgb_arr, k=3, crop_size=64)
        sdo_feats = compute_v3_image_features(rgb_arr, peak_vals, peak_xs)

        d_t = tf.convert_to_tensor(rgb_224[None, ...], dtype=tf.float32)
        a_t = tf.convert_to_tensor(ar_crops[None, ...], dtype=tf.float32)
        raw_logits = worker_models["vision_v3"]((d_t, a_t), training=False).numpy()
        sdo_feats["vision_mx_logit"] = float(raw_logits[0, 0])
        sdo_feats["vision_x_logit"] = float(raw_logits[0, 1])
    else:
        print("Notice: SDO images unavailable; running Tier-1 GOES-XRS fallback (Sz = 0).")

    xrs_df = _read_optional_csv(raw_dir / "live_xrs_hourly_14d.csv")
    flares_df = _read_optional_csv(raw_dir / "live_flares_30d.csv")
    srs_df = _read_optional_csv(raw_dir / "live_srs_30d.csv")
    goes_status = "OK" if (xrs_df is not None and not xrs_df.empty) else "CACHED_OR_WARMUP"

    now_utc = pd.Timestamp.now(tz="UTC")
    row_dict, details_payload = evaluate_flare_v4(
        now_utc,
        meta=meta,
        xrs_df=xrs_df,
        flares_df=flares_df,
        srs_df=srs_df,
        sdo_feats=sdo_feats,
        worker_models=worker_models,
        goes_status=goes_status,
    )
    _write_outputs(row_dict, details_payload, data_dir=data_dir)
    print(
        f"FLARE v4.0.1 | M+ 24h: {row_dict['flare_probability']:.2%} | "
        f"X-Class 24h: {row_dict['x_prob_24h']:.2%} | XRS Bg: {row_dict['xrs_background_class']} | "
        f"SRS: {row_dict['srs_max_mag_class']} | STATUS: {row_dict['risk_level']}"
    )


if __name__ == "__main__":
    main()
