"""Live GFZ Potsdam hourly Hp60 index fetcher and 60-day rolling cache manager.

Uses the keyless GFZ JSON API:
  https://kp.gfz.de/app/json/?start=<YYYY-MM-DDTHH:MM:SSZ>&end=<YYYY-MM-DDTHH:MM:SSZ>&index=Hp60

Negative sentinel values (< 0) are masked to NaN. On any network/parse outage,
the existing cached `data/raw/live_hp60_60d.csv` is preserved untouched so
downstream Kp v3.2 feature engineering falls back seamlessly to confirmed kp_lag3h.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"

GFZ_HP60_JSON_URL = "https://kp.gfz.de/app/json/"
HP60_CACHE_NAME = "live_hp60_60d.csv"
HP60_COLS = ["time", "hp60"]
COLD_FETCH_DAYS = 60
WARM_FETCH_DAYS = 7
KEEP_DAYS = 62
DEFAULT_FAST_THROTTLE_SEC = 1800.0
USER_AGENT = "prism-space-weather-api/kp-v3.2"


def _atomic_write_csv(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(target)


def parse_gfz_hp60_json(payload: dict[str, Any] | Any) -> pd.DataFrame:
    """Parses GFZ `app/json` payload, treating negative sentinel values as NaN."""
    if not isinstance(payload, dict):
        return pd.DataFrame(columns=HP60_COLS)
    dt_raw = payload.get("datetime")
    vals_raw = payload.get("Hp60")
    if not isinstance(dt_raw, list) or not isinstance(vals_raw, list):
        return pd.DataFrame(columns=HP60_COLS)
    if len(dt_raw) == 0 or len(dt_raw) != len(vals_raw):
        return pd.DataFrame(columns=HP60_COLS)

    ts = pd.to_datetime(dt_raw, utc=True, errors="coerce")
    vals = pd.to_numeric(pd.Series(vals_raw), errors="coerce").to_numpy(dtype=np.float64)
    vals = np.where(vals < 0.0, np.nan, vals)

    df = pd.DataFrame({"_ts": ts, "hp60": vals})
    df = df.dropna(subset=["_ts"]).copy()
    if df.empty:
        return pd.DataFrame(columns=HP60_COLS)

    df["_ts"] = df["_ts"].dt.floor("1h")
    df = df.sort_values("_ts").drop_duplicates(subset=["_ts"], keep="last")
    df["time"] = df["_ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return df[HP60_COLS].reset_index(drop=True)


def _load_cached_hp60(cache_path: Path) -> pd.DataFrame:
    if not cache_path.is_file():
        return pd.DataFrame(columns=HP60_COLS)
    try:
        df = pd.read_csv(cache_path)
    except Exception:
        return pd.DataFrame(columns=HP60_COLS)
    if df.empty or "time" not in df.columns or "hp60" not in df.columns:
        return pd.DataFrame(columns=HP60_COLS)
    df["_ts"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df["hp60"] = pd.to_numeric(df["hp60"], errors="coerce")
    df.loc[df["hp60"] < 0.0, "hp60"] = np.nan
    df = df.dropna(subset=["_ts"]).sort_values("_ts").drop_duplicates(subset=["_ts"], keep="last")
    df["time"] = df["_ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return df[HP60_COLS].reset_index(drop=True)


def _merge_hp60(existing: pd.DataFrame, incoming: pd.DataFrame, keep_days: int = KEEP_DAYS) -> pd.DataFrame:
    frames = [f for f in (existing, incoming) if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame(columns=HP60_COLS)
    merged = pd.concat(frames, ignore_index=True)
    merged["_ts"] = pd.to_datetime(merged["time"], utc=True, errors="coerce")
    merged["hp60"] = pd.to_numeric(merged["hp60"], errors="coerce")
    merged.loc[merged["hp60"] < 0.0, "hp60"] = np.nan
    merged = merged.dropna(subset=["_ts"]).sort_values("_ts")
    # Preserve last finite reading when GFZ revises an hour; prefer incoming non-null
    merged["_valid"] = merged["hp60"].notna().astype(int)
    merged = merged.sort_values(["_ts", "_valid"], kind="mergesort")
    merged = merged.drop_duplicates(subset=["_ts"], keep="last")
    cutoff = merged["_ts"].max() - pd.Timedelta(days=keep_days)
    merged = merged[merged["_ts"] >= cutoff].copy()
    merged["time"] = merged["_ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return merged[HP60_COLS].reset_index(drop=True)


def fetch_gfz_hp60(
    raw_dir: Path = RAW_DIR,
    *,
    throttle_sec: float = 0.0,
    now_utc: datetime | None = None,
    timeout: int = 20,
    max_retries: int = 2,
    backoff_sec: float = 1.5,
) -> dict[str, Any]:
    """Fetches rolling 60-day hourly Hp60 from GFZ Potsdam with safe cache preservation."""
    raw_dir = Path(raw_dir)
    cache_path = raw_dir / HP60_CACHE_NAME
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    else:
        now = now.astimezone(timezone.utc)

    existing = _load_cached_hp60(cache_path)

    if throttle_sec > 0 and cache_path.is_file() and not existing.empty:
        age_sec = max(0.0, time.time() - cache_path.stat().st_mtime)
        if age_sec < throttle_sec:
            return {
                "df": existing,
                "status": "CACHED",
                "rows": len(existing),
                "throttled": True,
                "cache_age_sec": round(age_sec, 1),
                "error": None,
            }

    # Expand lookback automatically when cache is cold or spans < 50 days
    lookback_days = COLD_FETCH_DAYS
    if not existing.empty:
        ex_ts = pd.to_datetime(existing["time"], utc=True, errors="coerce").dropna()
        if not ex_ts.empty and (ex_ts.max() - ex_ts.min()).total_seconds() >= 50.0 * 86400.0:
            lookback_days = WARM_FETCH_DAYS

    start_dt = now - timedelta(days=lookback_days)
    params = {
        "start": start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "index": "Hp60",
    }
    headers = {"User-Agent": USER_AGENT}

    last_err: str | None = None
    parsed = pd.DataFrame(columns=HP60_COLS)
    for attempt in range(max_retries):
        try:
            resp = requests.get(GFZ_HP60_JSON_URL, params=params, headers=headers, timeout=timeout)
            if resp.status_code == 200:
                payload = resp.json()
                parsed = parse_gfz_hp60_json(payload)
                if not parsed.empty:
                    last_err = None
                    break
                last_err = "Empty or malformed GFZ Hp60 JSON payload"
            else:
                last_err = f"HTTP {resp.status_code} from GFZ Hp60 API"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt < max_retries - 1 and backoff_sec > 0:
            time.sleep(backoff_sec * (attempt + 1))

    if not parsed.empty:
        merged = _merge_hp60(existing, parsed, keep_days=KEEP_DAYS)
        _atomic_write_csv(merged, cache_path)
        return {
            "df": merged,
            "status": "OK",
            "rows": len(merged),
            "throttled": False,
            "error": None,
        }

    if not existing.empty:
        return {
            "df": existing,
            "status": "CACHED",
            "rows": len(existing),
            "throttled": False,
            "error": last_err or "GFZ Hp60 unavailable; retained cache",
        }

    return {
        "df": pd.DataFrame(columns=HP60_COLS),
        "status": "DEGRADED",
        "rows": 0,
        "throttled": False,
        "error": last_err or "GFZ Hp60 unavailable and no cache present",
    }


def main(raw_dir: Path = RAW_DIR, throttle_sec: float = 0.0) -> dict[str, Any]:
    res = fetch_gfz_hp60(raw_dir=raw_dir, throttle_sec=throttle_sec)
    print(
        f"GFZ Hp60 ingest ({res['status']}): rows={res['rows']}"
        + (f" | note={res['error']}" if res.get("error") else "")
    )
    return res


if __name__ == "__main__":
    main()
