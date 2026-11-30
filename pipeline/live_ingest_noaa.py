import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SOLARWIND_FILE = DATA_DIR / "live_solarwind.csv"

# --------------------------------------------------
# NOAA SWPC Real-Time Telemetry & Auxiliary Feeds
# --------------------------------------------------
PLASMA_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json"
MAG_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json"
KP_URL = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json"
KP_CONFIRMED_URL = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"
ACE_SWEPAM_1H_URL = "https://services.swpc.noaa.gov/json/ace/swepam/ace_swepam_1h.json"
ACE_MAG_1H_URL = "https://services.swpc.noaa.gov/json/ace/mag/ace_mag_1h.json"

XRS_PRIMARY_URL = "https://services.swpc.noaa.gov/json/goes/primary/xrays-7-day.json"
XRS_SECONDARY_URL = "https://services.swpc.noaa.gov/json/goes/secondary/xrays-7-day.json"
FLARES_PRIMARY_URL = "https://services.swpc.noaa.gov/json/goes/primary/xray-flares-7-day.json"
FLARES_SECONDARY_URL = "https://services.swpc.noaa.gov/json/goes/secondary/xray-flares-7-day.json"
SRS_URL = "https://services.swpc.noaa.gov/json/solar_regions.json"
PROTONS_PRIMARY_URL = "https://services.swpc.noaa.gov/json/goes/primary/integral-protons-7-day.json"
PROTONS_SECONDARY_URL = "https://services.swpc.noaa.gov/json/goes/secondary/integral-protons-7-day.json"

MIN_HISTORY_HOURS_BEFORE_BACKFILL = 72
BACKFILL_WINDOW_HOURS = 168

MCINTOSH_Z_MAP = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "H": 2}
MCINTOSH_P_MAP = {"x": 0, "r": 1, "s": 2, "a": 3, "h": 4, "k": 5}
MCINTOSH_C_MAP = {"x": 0, "o": 1, "i": 2, "c": 3}
FLARE_CLASS_RE = re.compile(r"^([BCMX])(\d+(?:\.\d+)?)?$")
SRS_COLS = [
    "date",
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
XRS_HOURLY_COLS = [
    "time",
    "n_min",
    "xrsb_p10",
    "xrsb_med",
    "xrsb_max",
    "xrsb_std",
    "xrsa_med",
    "xrsa_max",
    "hard_med",
    "hard_p90",
]
FLARE_EVENT_COLS = ["beginTime", "classType", "cls", "mag", "is_x", "score"]
PROTON_HOURLY_COLS = ["time", "p10"]
KP_CONFIRMED_COLS = ["time", "kp"]


def _write_csv_atomic(df: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_path.with_name(f".{target_path.name}.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(target_path)


def _fetch_json_urls(urls: list[str], retries: int = 2, delay: float = 1.5, timeout: int = 25):
    for url in urls:
        for attempt in range(retries):
            try:
                r = requests.get(url, timeout=timeout)
                if r.status_code != 200 or not r.text.strip():
                    time.sleep(delay)
                    continue
                return r.json()
            except Exception:
                if attempt < retries - 1:
                    time.sleep(delay)
    return None


def fetch_table(url, time_col, retries=3, delay=2):
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=25)
            if r.status_code != 200:
                print(f"Warning: NOAA returned status {r.status_code} for {url}. Retrying...")
                time.sleep(delay)
                continue

            text = r.text.strip()
            if not text or not text.startswith("["):
                print(f"Warning: Malformed response from {url}. Retrying...")
                time.sleep(delay)
                continue

            raw = r.json()
            if not raw:
                print(f"Warning: Empty dataset from {url}. Retrying...")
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
            print(f"Attempt {attempt + 1}/{retries} failed for {url}: {e}")
            if attempt == retries - 1:
                raise RuntimeError(f"Failed permanently to fetch or decode JSON for {url}") from e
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
        print(f"Warning: ACE 1h historical backfill skipped ({exc}).")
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

    print(f"Backfilled {len(missing_ace)} hourly ACE 1h records prior to RTSW window.")
    merged = pd.concat([missing_ace, combined], ignore_index=True)
    merged = merged.drop_duplicates(subset=["time"], keep="last")
    return merged.sort_values("time").reset_index(drop=True)


# --------------------------------------------------
# Auxiliary Feed Parsers (Strictly Causal & Unscaled)
# --------------------------------------------------
def parse_xrays_to_hourly(raw_records: list[dict] | None) -> pd.DataFrame:
    """Aggregates GOES 1-min 0.05-0.4nm (XRS-A) and 0.1-0.8nm (XRS-B) flux to hourly stats."""
    if not raw_records:
        return pd.DataFrame(columns=XRS_HOURLY_COLS)

    df = pd.DataFrame(raw_records)
    if df.empty or "time_tag" not in df.columns or "flux" not in df.columns or "energy" not in df.columns:
        return pd.DataFrame(columns=XRS_HOURLY_COLS)

    df["time"] = pd.to_datetime(df["time_tag"], utc=True, errors="coerce")
    df["flux"] = pd.to_numeric(df["flux"], errors="coerce")
    df["energy"] = df["energy"].astype(str).str.strip()
    df = df.dropna(subset=["time", "flux"])
    df = df[df["energy"].isin({"0.05-0.4nm", "0.1-0.8nm"})]
    if df.empty:
        return pd.DataFrame(columns=XRS_HOURLY_COLS)

    piv = df.pivot_table(index="time", columns="energy", values="flux", aggfunc="last").sort_index()
    b_raw = piv["0.1-0.8nm"].to_numpy(dtype=np.float64) if "0.1-0.8nm" in piv.columns else np.full(len(piv), np.nan)
    a_raw = piv["0.05-0.4nm"].to_numpy(dtype=np.float64) if "0.05-0.4nm" in piv.columns else np.full(len(piv), np.nan)

    # Mask fill/corrupt minutes; apply ZERO legacy 0.7x or 1.34x scaling on live GOES-R
    b_raw[(~np.isfinite(b_raw)) | (b_raw <= 1e-10) | (b_raw >= 1e-1)] = np.nan
    a_raw[(~np.isfinite(a_raw)) | (a_raw <= 1e-11) | (a_raw >= 1e-1)] = np.nan

    sub = pd.DataFrame({"time": piv.index, "b": b_raw, "a": a_raw}).dropna(subset=["b"])
    if sub.empty:
        return pd.DataFrame(columns=XRS_HOURLY_COLS)

    sub["log_b"] = np.log10(np.clip(sub["b"].to_numpy(), 1e-9, 1e-1))
    a_safe = np.where(np.isfinite(sub["a"].to_numpy()), sub["a"].to_numpy(), 1e-9)
    sub["log_a"] = np.log10(np.clip(a_safe, 1e-9, 1e-1))
    sub["hard"] = sub["log_a"] - sub["log_b"]
    sub["hour_bin"] = sub["time"].dt.floor("1h")

    grp = sub.groupby("hour_bin", sort=True)
    out = pd.DataFrame({
        "time": grp["log_b"].count().index,
        "n_min": grp["log_b"].count().to_numpy(dtype=np.int16),
        "xrsb_p10": grp["log_b"].quantile(0.10).to_numpy(dtype=np.float32),
        "xrsb_med": grp["log_b"].median().to_numpy(dtype=np.float32),
        "xrsb_max": grp["log_b"].max().to_numpy(dtype=np.float32),
        "xrsb_std": grp["log_b"].std().fillna(0.0).to_numpy(dtype=np.float32),
        "xrsa_med": grp["log_a"].median().to_numpy(dtype=np.float32),
        "xrsa_max": grp["log_a"].max().to_numpy(dtype=np.float32),
        "hard_med": grp["hard"].median().to_numpy(dtype=np.float32),
        "hard_p90": grp["hard"].quantile(0.90).to_numpy(dtype=np.float32),
    })
    return out


def parse_flares_records(raw_records: list[dict] | None) -> pd.DataFrame:
    """Parses all B/C/M/X flare events from NOAA GOES flare catalog."""
    if not raw_records:
        return pd.DataFrame(columns=FLARE_EVENT_COLS)

    base_map = {"B": 0.0, "C": 1.0, "M": 2.0, "X": 3.0}
    rows = []
    for ev in raw_records:
        if not isinstance(ev, dict):
            continue
        cls_raw = str(ev.get("max_class") or ev.get("current_class") or "").strip().upper()
        m = FLARE_CLASS_RE.match(cls_raw)
        if not m:
            continue
        t_raw = ev.get("begin_time") or ev.get("max_time") or ev.get("time_tag")
        if not t_raw:
            continue
        ts = pd.to_datetime(t_raw, utc=True, errors="coerce")
        if pd.isna(ts):
            continue
        cls_letter = m.group(1)
        mag = float(m.group(2)) if m.group(2) else 1.0
        score = base_map[cls_letter] + float(np.log10(max(mag, 0.1)))
        rows.append({
            "beginTime": ts.isoformat(),
            "classType": cls_raw,
            "cls": cls_letter,
            "mag": mag,
            "is_x": int(cls_letter == "X"),
            "score": round(score, 5),
        })

    if not rows:
        return pd.DataFrame(columns=FLARE_EVENT_COLS)
    df = pd.DataFrame(rows, columns=FLARE_EVENT_COLS)
    df["_ts"] = pd.to_datetime(df["beginTime"], utc=True)
    df = df.sort_values("_ts").drop_duplicates(subset=["beginTime", "classType"], keep="last")
    return df.drop(columns=["_ts"]).reset_index(drop=True)


def parse_srs_records(raw_records: list[dict] | None, fallback_date: str | None = None) -> pd.DataFrame:
    """Aggregates daily NOAA active-region records into matching SRS features."""
    if not raw_records:
        return pd.DataFrame(columns=SRS_COLS)

    by_date: dict[str, dict] = {}
    default_date = fallback_date or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")

    def _bucket(d_str: str) -> dict:
        if d_str not in by_date:
            by_date[d_str] = {
                "date": d_str,
                "n_regions": 0,
                "total_area": 0,
                "max_area": 0,
                "total_spots": 0,
                "max_mcintosh": 0,
                "n_beta_gamma": 0,
                "n_delta": 0,
                "n_bgd": 0,
                "max_mag_rank": 0,
                "east_area": 0,
                "west_area": 0,
            }
        return by_date[d_str]

    for rec in raw_records:
        if not isinstance(rec, dict):
            continue
        d_raw = str(
            rec.get("observed_date")
            or rec.get("date")
            or rec.get("report_date")
            or default_date
        )[:10]
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", d_raw):
            d_raw = default_date
        b = _bucket(d_raw)

        reg_id = rec.get("region") or rec.get("number")
        if reg_id in (None, "", "None", 0) and rec.get("area") in (None, ""):
            continue

        try:
            area = max(0, int(float(rec.get("area") or 0)))
        except (TypeError, ValueError):
            area = 0
        try:
            spots = max(0, int(float(rec.get("number_spots") or rec.get("num_spots") or rec.get("spots") or 0)))
        except (TypeError, ValueError):
            spots = 0

        b["n_regions"] += 1
        b["total_area"] += area
        b["max_area"] = max(b["max_area"], area)
        b["total_spots"] += spots

        loc = str(rec.get("location") or "").upper()
        if "E" in loc:
            b["east_area"] += area
        elif "W" in loc:
            b["west_area"] += area
        else:
            lon = rec.get("longitude")
            if lon is not None:
                try:
                    if float(lon) < 0:
                        b["east_area"] += area
                    elif float(lon) > 0:
                        b["west_area"] += area
                except (TypeError, ValueError):
                    pass

        z_cls = str(rec.get("spot_class") or rec.get("z_class") or rec.get("zurich") or "").strip()
        if len(z_cls) == 3:
            mc = (
                MCINTOSH_Z_MAP.get(z_cls[0].upper(), 0)
                + MCINTOSH_P_MAP.get(z_cls[1].lower(), 0)
                + MCINTOSH_C_MAP.get(z_cls[2].lower(), 0)
            )
            b["max_mcintosh"] = max(b["max_mcintosh"], mc)

        mag = str(rec.get("mag_class") or rec.get("mag_type") or "").upper().strip()
        is_bg = ("BETA-GAMMA" in mag) or ("GAMMA" in mag) or ("BG" in mag) or (mag == "G")
        is_delta = ("DELTA" in mag) or bool(re.match(r"^[ABG]*D$", mag))
        if is_bg and is_delta:
            b["n_bgd"] += 1
            b["n_delta"] += 1
            b["n_beta_gamma"] += 1
            rank = 5
        elif is_delta:
            b["n_delta"] += 1
            rank = 4
        elif is_bg:
            b["n_beta_gamma"] += 1
            rank = 3
        elif "BETA" in mag or mag == "B":
            rank = 2
        elif mag:
            rank = 1
        else:
            rank = 0
        b["max_mag_rank"] = max(b["max_mag_rank"], rank)

    if not by_date:
        return pd.DataFrame(columns=SRS_COLS)

    out_rows = []
    for d_str in sorted(by_date):
        b = by_date[d_str]
        east, west = b["east_area"], b["west_area"]
        ew_asym = (east - west) / (east + west + 1.0)
        out_rows.append({
            "date": d_str,
            "srs_n_regions": int(b["n_regions"]),
            "srs_total_area": int(b["total_area"]),
            "srs_max_area": int(b["max_area"]),
            "srs_total_spots": int(b["total_spots"]),
            "srs_max_mcintosh": int(b["max_mcintosh"]),
            "srs_n_beta_gamma": int(b["n_beta_gamma"]),
            "srs_n_delta": int(b["n_delta"]),
            "srs_n_bgd": int(b["n_bgd"]),
            "srs_max_mag_rank": int(b["max_mag_rank"]),
            "srs_ew_area_asym": float(ew_asym),
        })
    return pd.DataFrame(out_rows, columns=SRS_COLS)


def parse_protons_records(raw_records: list[dict] | None) -> pd.DataFrame:
    """Filters NOAA integral protons strictly to '>=10 MeV' and aggregates hourly means."""
    if not raw_records:
        return pd.DataFrame(columns=PROTON_HOURLY_COLS)

    df = pd.DataFrame(raw_records)
    if df.empty or "energy" not in df.columns or "flux" not in df.columns or "time_tag" not in df.columns:
        return pd.DataFrame(columns=PROTON_HOURLY_COLS)

    df = df[df["energy"].astype(str).str.strip() == ">=10 MeV"].copy()
    if df.empty:
        return pd.DataFrame(columns=PROTON_HOURLY_COLS)

    df["time"] = pd.to_datetime(df["time_tag"], utc=True, errors="coerce")
    df["flux"] = pd.to_numeric(df["flux"], errors="coerce")
    df = df.dropna(subset=["time", "flux"])
    df = df[(df["flux"] > 0.0) & (df["flux"] < 1e7)]
    if df.empty:
        return pd.DataFrame(columns=PROTON_HOURLY_COLS)

    df["hour_bin"] = df["time"].dt.floor("1h")
    grp = df.groupby("hour_bin", sort=True)["flux"].mean()
    return pd.DataFrame({"time": grp.index, "p10": grp.to_numpy(dtype=np.float32)})


def _merge_time_buffer(
    new_df: pd.DataFrame,
    csv_path: Path,
    cols: list[str],
    time_col: str,
    keep_days: int,
) -> pd.DataFrame:
    if csv_path.exists():
        try:
            old_df = pd.read_csv(csv_path)
            if not old_df.empty and time_col in old_df.columns:
                combined = pd.concat([old_df, new_df], ignore_index=True) if not new_df.empty else old_df
            else:
                combined = new_df
        except Exception:
            combined = new_df
    else:
        combined = new_df

    if combined.empty:
        return pd.DataFrame(columns=cols)

    combined["_ts"] = pd.to_datetime(combined[time_col], utc=True, errors="coerce")
    combined = combined.dropna(subset=["_ts"]).sort_values("_ts")
    combined = combined.drop_duplicates(subset=["_ts"], keep="last")
    cutoff = combined["_ts"].max() - pd.Timedelta(days=keep_days)
    combined = combined[combined["_ts"] >= cutoff].copy()
    combined[time_col] = combined["_ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out = combined[[c for c in cols if c in combined.columns]].reset_index(drop=True)
    _write_csv_atomic(out, csv_path)
    return out


def update_kp_observed_7d_buffer(
    data_dir: Path = DATA_DIR,
    kp_fallback_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Updates strictly causal observed/estimated Kp history (drops future predicted rows)."""
    raw = _fetch_json_urls([KP_CONFIRMED_URL])
    df = pd.DataFrame(columns=KP_CONFIRMED_COLS)
    now_utc = pd.Timestamp.now(tz="UTC")

    if raw and isinstance(raw, list):
        try:
            if isinstance(raw[0], list):
                cand = pd.DataFrame(raw[1:], columns=raw[0])
            elif isinstance(raw[0], dict):
                cand = pd.DataFrame(raw)
            else:
                cand = pd.DataFrame()
            if not cand.empty:
                t_col = "time_tag" if "time_tag" in cand.columns else "time"
                k_col = next((c for c in ("Kp", "kp", "kp_index") if c in cand.columns), None)
                if t_col in cand.columns and k_col:
                    cand["time"] = pd.to_datetime(cand[t_col], utc=True, errors="coerce")
                    cand["kp"] = pd.to_numeric(cand[k_col], errors="coerce")
                    cand = cand.dropna(subset=["time", "kp"])
                    cand = cand[cand["time"] <= now_utc]
                    df = cand[KP_CONFIRMED_COLS]
        except Exception as exc:
            print(f"Warning: Could not parse confirmed Kp feed ({exc}).")

    if df.empty and kp_fallback_df is not None and not kp_fallback_df.empty:
        cand = kp_fallback_df.copy()
        if "observed" in cand.columns:
            cand = cand[cand["observed"].astype(str).str.lower() != "predicted"]
        if "time" in cand.columns and "kp" in cand.columns:
            cand["time"] = pd.to_datetime(cand["time"], utc=True, errors="coerce")
            cand["kp"] = pd.to_numeric(cand["kp"], errors="coerce")
            cand = cand.dropna(subset=["time", "kp"])
            cand = cand[cand["time"] <= now_utc]
            df = cand[KP_CONFIRMED_COLS]

    return _merge_time_buffer(
        df,
        data_dir / "live_kp_observed_7d.csv",
        KP_CONFIRMED_COLS,
        "time",
        keep_days=10,
    )


def update_xrs_hourly_buffer(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    raw = _fetch_json_urls([XRS_PRIMARY_URL, XRS_SECONDARY_URL])
    df = parse_xrays_to_hourly(raw if isinstance(raw, list) else None)
    return _merge_time_buffer(
        df,
        data_dir / "live_xrs_hourly_14d.csv",
        XRS_HOURLY_COLS,
        "time",
        keep_days=16,
    )


def update_flares_buffer(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    raw = _fetch_json_urls([FLARES_PRIMARY_URL, FLARES_SECONDARY_URL])
    new_df = parse_flares_records(raw if isinstance(raw, list) else None)
    csv_path = data_dir / "live_flares_30d.csv"

    if csv_path.exists():
        try:
            old_df = pd.read_csv(csv_path)
            combined = pd.concat([old_df, new_df], ignore_index=True) if not new_df.empty else old_df
        except Exception:
            combined = new_df
    else:
        combined = new_df

    if combined.empty:
        return pd.DataFrame(columns=FLARE_EVENT_COLS)

    combined["_ts"] = pd.to_datetime(combined["beginTime"], utc=True, errors="coerce")
    combined = combined.dropna(subset=["_ts"]).sort_values("_ts")
    combined["beginTime"] = combined["_ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    combined = combined.drop_duplicates(subset=["beginTime", "classType"], keep="last")
    cutoff = combined["_ts"].max() - pd.Timedelta(days=32)
    combined = combined[combined["_ts"] >= cutoff]
    out = combined[FLARE_EVENT_COLS].reset_index(drop=True)
    _write_csv_atomic(out, csv_path)
    return out


def update_srs_buffer(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    raw = _fetch_json_urls([SRS_URL])
    new_df = parse_srs_records(raw if isinstance(raw, list) else None)
    csv_path = data_dir / "live_srs_30d.csv"

    if csv_path.exists():
        try:
            old_df = pd.read_csv(csv_path)
            combined = pd.concat([old_df, new_df], ignore_index=True) if not new_df.empty else old_df
        except Exception:
            combined = new_df
    else:
        combined = new_df

    if combined.empty:
        return pd.DataFrame(columns=SRS_COLS)

    combined = combined.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    combined = combined.tail(35).reset_index(drop=True)
    _write_csv_atomic(combined, csv_path)
    return combined


def update_protons_buffer(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    raw = _fetch_json_urls([PROTONS_PRIMARY_URL, PROTONS_SECONDARY_URL])
    df = parse_protons_records(raw if isinstance(raw, list) else None)
    return _merge_time_buffer(
        df,
        data_dir / "live_protons_15d.csv",
        PROTON_HOURLY_COLS,
        "time",
        keep_days=18,
    )


def main():
    print("Fetching live 1-minute telemetry...")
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
        raise RuntimeError("Invalid historical timestamps detected in live NOAA ingest")

    print("Updating local 7-day rolling buffer...")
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
    _write_csv_atomic(combined, SOLARWIND_FILE)
    _write_csv_atomic(kp, DATA_DIR / "live_kp_observed.csv")

    # Update shared Rev 5 state buffers for Kp v2.1, Flare v4.0.1, and SEP v1.2
    kp7d = update_kp_observed_7d_buffer(DATA_DIR, kp_fallback_df=kp)
    xrs14d = update_xrs_hourly_buffer(DATA_DIR)
    flr30d = update_flares_buffer(DATA_DIR)
    srs30d = update_srs_buffer(DATA_DIR)
    p15d = update_protons_buffer(DATA_DIR)

    print(
        f"Rolling buffers updated: SW={len(combined)}, Kp7d={len(kp7d)}, "
        f"XRS14d={len(xrs14d)}, Flares30d={len(flr30d)}, SRS30d={len(srs30d)}, Protons15d={len(p15d)}"
    )
    print("Live NOAA ingestion complete")


if __name__ == "__main__":
    main()
