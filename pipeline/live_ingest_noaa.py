import time
from pathlib import Path
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SOLARWIND_FILE = DATA_DIR / "live_solarwind.csv"

# --------------------------------------------------
# FIX: THE LOCAL ROLLING BUFFER
# We use the hyper-reliable 1-minute endpoints and stitch them
# locally so we never rely on NOAA's 7-day file availability!
# --------------------------------------------------
PLASMA_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json"
MAG_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json"
KP_URL = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json"
ACE_SWEPAM_1H_URL = "https://services.swpc.noaa.gov/json/ace/swepam/ace_swepam_1h.json"
ACE_MAG_1H_URL = "https://services.swpc.noaa.gov/json/ace/mag/ace_mag_1h.json"
MIN_HISTORY_HOURS_BEFORE_BACKFILL = 72
BACKFILL_WINDOW_HOURS = 168


def fetch_table(url, time_col, retries=3, delay=2):
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=25)
            if r.status_code != 200:
                print(f"⚠️ Warning: NOAA returned status {r.status_code} for {url}. Retrying...")
                time.sleep(delay)
                continue

            text = r.text.strip()
            if not text or not text.startswith("["):
                print(f"⚠️ Warning: Malformed response from {url}. Retrying...")
                time.sleep(delay)
                continue

            raw = r.json()
            if not raw:
                print(f"⚠️ Warning: Empty dataset from {url}. Retrying...")
                time.sleep(delay)
                continue

            if isinstance(raw[0], list):
                df = pd.DataFrame(raw[1:], columns=raw[0])
            elif isinstance(raw[0], dict):
                df = pd.DataFrame(raw)
            else:
                raise RuntimeError(f"Unexpected JSON structure from {url}")

            if time_col not in df.columns:
                raise RuntimeError(f"Expected time column '{time_col}' not found")

            df["time"] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
            df = df.dropna(subset=["time"])
            return df

        except (requests.exceptions.RequestException, ValueError) as e:
            print(f"⚠️ Attempt {attempt + 1}/{retries} failed for {url}: {e}")
            if attempt == retries - 1:
                raise RuntimeError(f"❌ Failed permanently to fetch or decode JSON for {url}") from e
            time.sleep(delay)


def select_primary_stream(df: pd.DataFrame, quality_col: str) -> pd.DataFrame:
    """Keeps one best-quality row per timestamp, preferring NOAA active spacecraft."""
    if df.empty or "time" not in df.columns:
        return df

    work = df.copy()
    if "active" in work.columns:
        work["_active_rank"] = (
            work["active"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
        ).astype(int)
    else:
        work["_active_rank"] = 1

    if quality_col in work.columns:
        q = pd.to_numeric(work[quality_col], errors="coerce").fillna(999)
        work["_qual_rank"] = (q == 0).astype(int)
    else:
        work["_qual_rank"] = 0

    work = work.sort_values(["time", "_active_rank", "_qual_rank"], kind="mergesort")
    work = work.drop_duplicates(subset=["time"], keep="last")
    return work.drop(columns=["_active_rank", "_qual_rank"])


def _mask_physical_bounds(
    series: pd.Series,
    low: float,
    high: float,
    strict_low: bool = False,
) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    valid = vals.notna() & (vals > low if strict_low else vals >= low) & (vals <= high)
    return vals.where(valid)


def fetch_ace_1h_backfill(window_hours: int = BACKFILL_WINDOW_HOURS) -> pd.DataFrame:
    """Fetches hourly NOAA ACE plasma + MAG archives to fill up to 7 days on cold starts."""
    swepam = fetch_table(ACE_SWEPAM_1H_URL, "time_tag")
    mag = fetch_table(ACE_MAG_1H_URL, "time_tag")

    swepam = swepam.rename(columns={"dens": "density"})
    swepam["time"] = swepam["time"].dt.floor("1h")
    swepam["speed"] = (
        _mask_physical_bounds(swepam["speed"], 100.0, 2500.0)
        if "speed" in swepam.columns
        else pd.Series(float("nan"), index=swepam.index)
    )
    swepam["density"] = (
        _mask_physical_bounds(swepam["density"], 0.0, 500.0, strict_low=True)
        if "density" in swepam.columns
        else pd.Series(float("nan"), index=swepam.index)
    )
    swepam["temperature"] = (
        _mask_physical_bounds(swepam["temperature"], 0.0, 1e7, strict_low=True)
        if "temperature" in swepam.columns
        else pd.Series(float("nan"), index=swepam.index)
    )
    swepam = (
        swepam[["time", "speed", "density", "temperature"]]
        .sort_values("time")
        .drop_duplicates(subset=["time"], keep="last")
    )

    mag = mag.rename(columns={
        "gse_bz": "bz_gse",
        "gsm_by": "by_gsm",
        "gsm_bz": "bz_gsm",
        "gse_bx": "bx_gse",
        "gse_by": "by_gse",
        "gsm_bx": "bx_gsm",
    })
    mag["time"] = mag["time"].dt.floor("1h")
    mag["bt"] = (
        _mask_physical_bounds(mag["bt"], 0.0, 200.0, strict_low=True)
        if "bt" in mag.columns
        else pd.Series(float("nan"), index=mag.index)
    )
    mag_component_cols = [c for c in ("bz_gse", "by_gsm", "bz_gsm", "bx_gse", "by_gse", "bx_gsm") if c in mag.columns]
    for col in mag_component_cols:
        mag[col] = _mask_physical_bounds(mag[col], -200.0, 200.0)
    mag = (
        mag[["time", "bt", *mag_component_cols]]
        .sort_values("time")
        .drop_duplicates(subset=["time"], keep="last")
    )

    ace = pd.merge(swepam, mag, on="time", how="outer").sort_values("time").reset_index(drop=True)
    if not ace.empty:
        cutoff = ace["time"].max() - pd.Timedelta(hours=window_hours)
        ace = ace[ace["time"] >= cutoff].copy()
        ace["active_plasma"] = False
        ace["active_mag"] = False
        ace["source_plasma"] = "ACE_1H"
        ace["source_mag"] = "ACE_1H"
    return ace


def merge_with_historical_backfill(
    combined: pd.DataFrame,
    min_hours: int = MIN_HISTORY_HOURS_BEFORE_BACKFILL,
) -> pd.DataFrame:
    """Backfills missing pre-RTSW hours (up to 7 days) from NOAA ACE 1h when rolling buffer is short."""
    if combined.empty:
        return combined

    existing_hours = set(combined["time"].dt.floor("1h"))
    if len(existing_hours) >= min_hours:
        return combined

    try:
        ace_df = fetch_ace_1h_backfill(window_hours=BACKFILL_WINDOW_HOURS)
    except Exception as exc:
        print(f"⚠️ Warning: ACE 1h historical backfill skipped ({exc}).")
        return combined

    if ace_df.empty:
        return combined

    max_t = combined["time"].max()
    min_t = max_t - pd.Timedelta(days=7)
    missing_ace = ace_df[
        (ace_df["time"] >= min_t)
        & (ace_df["time"] <= max_t)
        & (~ace_df["time"].dt.floor("1h").isin(existing_hours))
    ]
    if missing_ace.empty:
        return combined

    print(f"📦 Backfilled {len(missing_ace)} hourly ACE 1h records prior to RTSW window.")
    merged = pd.concat([missing_ace, combined], ignore_index=True)
    merged = merged.drop_duplicates(subset=["time"], keep="last")
    return merged.sort_values("time").reset_index(drop=True)


def main():
    print("📡 Fetching live 1-minute telemetry...")
    plasma = fetch_table(PLASMA_URL, "time_tag")
    mag = fetch_table(MAG_URL, "time_tag")
    kp = fetch_table(KP_URL, "time_tag")

    plasma = plasma.rename(columns={
        "proton_density": "density",
        "proton_speed": "speed",
        "proton_temperature": "temperature",
    })

    for c in ["density", "speed", "temperature"]:
        if c in plasma.columns:
            plasma[c] = pd.to_numeric(plasma[c], errors="coerce")

    for c in ["bx_gsm", "by_gsm", "bz_gsm", "bx_gse", "by_gse", "bz_gse", "bt"]:
        if c in mag.columns:
            mag[c] = pd.to_numeric(mag[c], errors="coerce")

    if "kp" in kp.columns:
        kp["kp"] = pd.to_numeric(kp["kp"], errors="coerce")

    plasma = select_primary_stream(plasma, "overall_quality")
    mag = select_primary_stream(mag, "overall_quality")

    new_solarwind = pd.merge(
        plasma,
        mag,
        on="time",
        how="outer",
        suffixes=("_plasma", "_mag"),
    )

    if new_solarwind.empty or new_solarwind["time"].dt.year.min() < 2020:
        raise RuntimeError("❌ Invalid historical timestamps detected in live NOAA ingest")

    print("💾 Updating local 7-day rolling buffer...")
    if SOLARWIND_FILE.exists():
        old_solarwind = pd.read_csv(SOLARWIND_FILE)
        old_solarwind["time"] = pd.to_datetime(old_solarwind["time"], utc=True, errors="coerce")
        old_solarwind = old_solarwind.dropna(subset=["time"])
        combined = pd.concat([old_solarwind, new_solarwind], ignore_index=True)
    else:
        combined = new_solarwind

    combined = combined.drop_duplicates(subset=["time"], keep="last")
    combined = combined.sort_values("time").reset_index(drop=True)
    combined = merge_with_historical_backfill(combined)

    if not combined.empty:
        cutoff_time = combined["time"].max() - pd.Timedelta(days=7)
        combined = combined[combined["time"] >= cutoff_time]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(SOLARWIND_FILE, index=False)
    kp.to_csv(DATA_DIR / "live_kp_observed.csv", index=False)

    print(f"✅ Rolling buffer updated: {len(combined)} rows available.")
    print("✅ Live NOAA ingestion complete")


if __name__ == "__main__":
    main()
