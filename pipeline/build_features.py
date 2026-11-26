import pandas as pd
from pathlib import Path

RAW = Path("data/raw/live_solarwind.csv")
OUT = Path("data/processed/omni_features_live.csv")

def main():
    print("⚙️ Building physical features for deep learning sequence...")
    df = pd.read_csv(RAW)

    # --------------------------------------------------
    # TIME & RESAMPLING
    # --------------------------------------------------
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], utc=True)
    elif "time_tag_plasma" in df.columns:
        df["time"] = pd.to_datetime(df["time_tag_plasma"], utc=True)

    df = df.drop(columns=["time_tag_plasma", "time_tag_mag", "time_tag"], errors="ignore")
    df.set_index("time", inplace=True)

    # Resample to 1-Hour bins for the TCN
    df = df.resample("1h").mean(numeric_only=True)
    df = df.reset_index()

    if df["time"].dt.year.min() < 2000:
        raise RuntimeError("❌ Historical timestamps detected in LIVE pipeline. Aborting.")

    # --------------------------------------------------
    # STANDARDIZE NOAA SENSORS TO OMNI TRAINING DATA
    # --------------------------------------------------
    api_gse_cols = [c for c in df.columns if "gse" in c.lower()]
    df = df.drop(columns=api_gse_cols, errors="ignore")

    df = df.rename(columns={
        "density": "proton_density",
        "speed": "flow_speed",
        "bz_gsm": "bz_gse", # We treat GSM as GSE for the baseline prediction
    })

    # --------------------------------------------------
    # SENSOR BLACKOUT SHIELD
    # --------------------------------------------------
    safe_baselines = {
        "proton_density": 5.0,
        "flow_speed": 400.0,
        "bz_gse": 0.0,
        "bt": 5.0,
    }

    for col, baseline in safe_baselines.items():
        if col not in df.columns:
            df[col] = baseline
        else:
            df[col] = df[col].fillna(baseline)

    # --------------------------------------------------
    # CORE DERIVED PHYSICS
    # --------------------------------------------------
    # Dynamic Pressure (nPa)
    df["p_dyn"] = 1.6726e-6 * df["proton_density"] * df["flow_speed"]**2

    # --------------------------------------------------
    # CLEANUP (The TCN handles everything else)
    # --------------------------------------------------
    FINAL_COLS = ["time", "flow_speed", "bz_gse", "p_dyn", "bt"]
    
    # Ensure columns exist before slicing
    for f in FINAL_COLS:
        if f not in df.columns:
            df[f] = 0.0
            
    df = df[FINAL_COLS]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    
    print(f"✅ Live OMNI-equivalent features written to {OUT.name} ({len(df)} rows)")

if __name__ == "__main__":
    main()