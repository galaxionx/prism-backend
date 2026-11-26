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


def build_features(raw_path: Path = RAW, out_path: Path = OUT) -> pd.DataFrame:
    """Resamples 1-min NOAA RTSW telemetry to 1-hour bins matching OMNI TCN inputs."""
    print("⚙️ Building physical features for deep learning sequence...")
    df = pd.read_csv(raw_path)

    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], utc=True)
    elif "time_tag_plasma" in df.columns:
        df["time"] = pd.to_datetime(df["time_tag_plasma"], utc=True)
    else:
        raise ValueError("Missing timestamp column in live solarwind input")

    df = df.drop(columns=["time_tag_plasma", "time_tag_mag", "time_tag"], errors="ignore")
    df = df.dropna(subset=["time"]).set_index("time").sort_index()

    # Resample to 1-Hour bins for the TCN
    df = df.resample("1h").mean(numeric_only=True).reset_index()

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
