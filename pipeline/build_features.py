from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
RAW = BASE_DIR / "data" / "raw" / "live_solarwind.csv"
OUT = BASE_DIR / "data" / "processed" / "omni_features_live.csv"

SAFE_BASELINES = {
    "proton_density": 5.0,
    "flow_speed": 400.0,
    "bz_gse": 0.0,
    "bt": 5.0,
    "by_gsm": 0.0,
}

FINAL_COLS = [
    "time",
    "flow_speed",
    "bz_gse",
    "p_dyn",
    "bt",
    "proton_density",
    "by_gsm",
]


def _is_active_mask(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _resample_preferring_active(
    indexed_df: pd.DataFrame,
    value_cols: list[str],
    active_col: str | None,
) -> pd.DataFrame:
    """Resamples 1h bins preferring active-spacecraft rows whenever available in that hour."""
    cols = [c for c in value_cols if c in indexed_df.columns]
    if not cols:
        return pd.DataFrame(index=indexed_df.resample("1h").mean(numeric_only=True).index)

    numeric = indexed_df[cols].apply(pd.to_numeric, errors="coerce")
    all_hourly = numeric.resample("1h").mean()

    if active_col and active_col in indexed_df.columns:
        mask = _is_active_mask(indexed_df[active_col])
        if mask.any():
            active_hourly = numeric.loc[mask].resample("1h").mean().reindex(all_hourly.index)
            return active_hourly.combine_first(all_hourly)

    return all_hourly


def build_features(raw_path: Path = RAW, out_path: Path = OUT) -> pd.DataFrame:
    """Resamples 1-min NOAA RTSW telemetry to 1-hour bins matching OMNI TCN inputs."""
    print("⚙️ Building physical features for deep learning sequence...")
    raw_df = pd.read_csv(raw_path)

    if "time" in raw_df.columns:
        raw_df["time"] = pd.to_datetime(raw_df["time"], utc=True)
    elif "time_tag_plasma" in raw_df.columns:
        raw_df["time"] = pd.to_datetime(raw_df["time_tag_plasma"], utc=True)
    else:
        raise ValueError("Missing timestamp column in live solarwind input")

    raw_df = raw_df.drop(columns=["time_tag_plasma", "time_tag_mag", "time_tag"], errors="ignore")
    raw_df = raw_df.dropna(subset=["time"]).set_index("time").sort_index()

    plasma_hourly = _resample_preferring_active(
        raw_df,
        ["speed", "flow_speed", "density", "proton_density", "temperature"],
        "active_plasma" if "active_plasma" in raw_df.columns else None,
    )
    mag_hourly = _resample_preferring_active(
        raw_df,
        ["bt", "bz_gse", "bz_gsm", "by_gsm", "bx_gse", "by_gse", "bx_gsm"],
        "active_mag" if "active_mag" in raw_df.columns else None,
    )
    df = plasma_hourly.join(mag_hourly, how="outer").reset_index()

    if df.empty or df["time"].dt.year.min() < 2000:
        raise RuntimeError("❌ Historical or empty timestamps detected in LIVE pipeline. Aborting.")

    # Preserve authentic bz_gse when provided by NOAA MAG feed; fall back to bz_gsm where missing
    if "bz_gse" in df.columns and "bz_gsm" in df.columns:
        df["bz_gse"] = df["bz_gse"].fillna(df["bz_gsm"])
    elif "bz_gsm" in df.columns:
        df["bz_gse"] = df["bz_gsm"]

    df = df.rename(columns={
        "density": "proton_density",
        "speed": "flow_speed",
    })

    # Interpolate brief 1-2h telemetry gaps before applying baseline fallback
    for col, baseline in SAFE_BASELINES.items():
        if col not in df.columns:
            df[col] = baseline
        else:
            series = pd.to_numeric(df[col], errors="coerce")
            series = series.interpolate(method="linear", limit=2).ffill(limit=1)
            df[col] = series.fillna(baseline)

    # Dynamic Pressure (nPa): 1.6726e-6 * n_p [cm^-3] * V^2 [km/s]^2
    df["p_dyn"] = 1.6726e-6 * df["proton_density"] * (df["flow_speed"] ** 2)

    for col in FINAL_COLS:
        if col not in df.columns:
            df[col] = 0.0

    out_df = df[FINAL_COLS].copy()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    print(f"✅ Live OMNI-equivalent features written to {out_path.name} ({len(out_df)} rows)")
    return out_df


def main():
    build_features()


if __name__ == "__main__":
    main()
