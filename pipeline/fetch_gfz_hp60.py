"""Live GFZ Potsdam hourly Hp60 index fetcher and 60-day rolling cache manager.

Uses IPv4-pinned transport across a multi-source fallback chain so GitHub Actions
and headless cloud runners avoid dual-stack IPv6 unreachable / single-endpoint
timeout outages while keeping the 60-day rolling buffer (54.5d Carrington window)
intact:
  - Warm cache (>=50d span):
      1) https://kp.gfz.de/app/files/Hp60_ap60_nowcast.txt (fast static ASCII, ~30d)
      2) https://kp.gfz.de/app/json/ (7d window)
      3) https://kp.gfz-potsdam.de/app/json/ (7d window)
      4) https://kp.gfz-potsdam.de/app/files/Hp60_ap60_nowcast.txt
      5) ftp.gfz.de passive FTP /pub/home/obs/Hpo/Hp60/Hp60_ap60_nowcast.txt
  - Cold cache (missing/empty or <50d span):
      1) https://kp.gfz.de/app/json/ (60d window)
      2) https://kp.gfz-potsdam.de/app/json/ (60d window)
      3) https://kp.gfz.de/app/files/Hp60_ap60_nowcast.txt (~30d fallback)
      4) https://kp.gfz-potsdam.de/app/files/Hp60_ap60_nowcast.txt
      5) ftp.gfz.de passive FTP /pub/home/obs/Hpo/Hp60/Hp60_ap60_nowcast.txt

Negative sentinel values (< 0) are masked to NaN. On total upstream outage, any
existing `data/raw/live_hp60_60d.csv` is retained untouched so downstream Kp v3.2
feature engineering falls back seamlessly to confirmed `kp_lag3h`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import ftplib
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

from pipeline.http_ipv4 import DEFAULT_TIMEOUT, get_with_ipv4_retry, resolve_ipv4

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"

GFZ_HP60_NOWCAST_URL = "https://kp.gfz.de/app/files/Hp60_ap60_nowcast.txt"
GFZ_POTSDAM_HP60_NOWCAST_URL = "https://kp.gfz-potsdam.de/app/files/Hp60_ap60_nowcast.txt"
GFZ_HP60_JSON_URL = "https://kp.gfz.de/app/json/"
GFZ_POTSDAM_HP60_JSON_URL = "https://kp.gfz-potsdam.de/app/json/"
GFZ_FTP_HOST = "ftp.gfz.de"
GFZ_FTP_NOWCAST_PATH = "/pub/home/obs/Hpo/Hp60/Hp60_ap60_nowcast.txt"

HP60_CACHE_NAME = "live_hp60_60d.csv"
HP60_COLS = ["time", "hp60"]
COLD_FETCH_DAYS = 60
WARM_FETCH_DAYS = 7
WARM_CACHE_MIN_DAYS = 50.0
KEEP_DAYS = 62
DEFAULT_FAST_THROTTLE_SEC = 1800.0
FTP_TIMEOUT_SEC = 15.0
USER_AGENT = "prism-space-weather-api/kp-v3.2"


class _Ipv4EpsvFTP(ftplib.FTP):
    """IPv4 FTP client supporting servers that answer PASV with 229 EPSV."""

    def makepasv(self) -> tuple[str, int]:
        resp = self.sendcmd("PASV")
        if resp.startswith("229"):
            return ftplib.parse229(resp, self.sock.getpeername())
        return ftplib.parse227(resp)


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


def parse_gfz_hp60_nowcast_txt(text: str) -> pd.DataFrame:
    """Parses GFZ Hpo whitespace ASCII (`Hp60_ap60_nowcast.txt`).

    Columns: 0=YYYY, 1=MM, 2=DD, 3=hh.h (interval start), 7=Hp60 (`< 0` -> NaN).
    """
    if not isinstance(text, str) or not text.strip():
        return pd.DataFrame(columns=HP60_COLS)

    rows: list[tuple[datetime, float]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        try:
            year = int(parts[0])
            month = int(parts[1])
            day = int(parts[2])
            hh_int = int(round(float(parts[3])))
            ts = datetime(year, month, day, tzinfo=timezone.utc) + timedelta(hours=hh_int)
            val = float(parts[7])
            if not math.isfinite(val) or val < 0.0:
                val = float("nan")
        except (ValueError, OverflowError):
            continue
        rows.append((ts, val))

    if not rows:
        return pd.DataFrame(columns=HP60_COLS)

    df = pd.DataFrame(rows, columns=["_ts", "hp60"])
    df["_ts"] = pd.to_datetime(df["_ts"], utc=True)
    df = df.sort_values("_ts").drop_duplicates(subset=["_ts"], keep="last")
    df["time"] = df["_ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return df[HP60_COLS].reset_index(drop=True)


def _fetch_gfz_nowcast_ftp(
    host: str = GFZ_FTP_HOST,
    remote_path: str = GFZ_FTP_NOWCAST_PATH,
    timeout: float = FTP_TIMEOUT_SEC,
) -> str:
    """Fetches `Hp60_ap60_nowcast.txt` over IPv4 passive FTP using stdlib `ftplib`."""
    ipv4_addr = resolve_ipv4(host, 21)
    lines: list[str] = []
    with _Ipv4EpsvFTP(timeout=timeout) as ftp:
        ftp.connect(ipv4_addr, 21)
        ftp.login()
        ftp.set_pasv(True)
        ftp.retrlines(f"RETR {remote_path}", lines.append)
    return "\n".join(lines)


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


def _cache_is_warm(existing: pd.DataFrame) -> bool:
    if existing.empty:
        return False
    ex_ts = pd.to_datetime(existing["time"], utc=True, errors="coerce").dropna()
    if ex_ts.empty:
        return False
    return (ex_ts.max() - ex_ts.min()).total_seconds() >= WARM_CACHE_MIN_DAYS * 86400.0


def _try_nowcast_txt(
    url: str,
    *,
    headers: dict[str, str],
    timeout: tuple[float, float] | float,
    max_retries: int,
    backoff_sec: float,
) -> tuple[pd.DataFrame, str | None]:
    resp, err = get_with_ipv4_retry(
        url,
        getter=requests.get,
        headers=headers,
        timeout=timeout,
        max_retries=max_retries,
        backoff_sec=backoff_sec,
    )
    if resp is None:
        return pd.DataFrame(columns=HP60_COLS), err
    parsed = parse_gfz_hp60_nowcast_txt(resp.text)
    if parsed.empty or not parsed["hp60"].notna().any():
        return pd.DataFrame(columns=HP60_COLS), f"Empty or all-missing Hp60 ASCII from {url}"
    return parsed, None


def _try_json_api(
    url: str,
    *,
    start_dt: datetime,
    end_dt: datetime,
    headers: dict[str, str],
    timeout: tuple[float, float] | float,
    max_retries: int,
    backoff_sec: float,
) -> tuple[pd.DataFrame, str | None]:
    params = {
        "start": start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end": end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "index": "Hp60",
    }
    resp, err = get_with_ipv4_retry(
        url,
        getter=requests.get,
        params=params,
        headers=headers,
        timeout=timeout,
        max_retries=max_retries,
        backoff_sec=backoff_sec,
    )
    if resp is None:
        return pd.DataFrame(columns=HP60_COLS), err
    try:
        payload = resp.json()
    except ValueError as exc:
        return pd.DataFrame(columns=HP60_COLS), f"Malformed GFZ JSON from {url}: {exc}"
    parsed = parse_gfz_hp60_json(payload)
    if parsed.empty or not parsed["hp60"].notna().any():
        return pd.DataFrame(columns=HP60_COLS), f"Empty or all-missing GFZ Hp60 JSON from {url}"
    return parsed, None


def fetch_gfz_hp60(
    raw_dir: Path = RAW_DIR,
    *,
    throttle_sec: float = 0.0,
    now_utc: datetime | None = None,
    timeout: tuple[float, float] | float = DEFAULT_TIMEOUT,
    ftp_timeout: float = FTP_TIMEOUT_SEC,
    max_retries: int = 2,
    backoff_sec: float = 1.0,
) -> dict[str, Any]:
    """Fetches rolling 60-day hourly Hp60 from GFZ Potsdam via IPv4 fallback chain."""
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
                "source": "cache",
                "rows": len(existing),
                "throttled": True,
                "cache_age_sec": round(age_sec, 1),
                "error": None,
                "attempts": [],
            }

    warm = _cache_is_warm(existing)
    lookback_days = WARM_FETCH_DAYS if warm else COLD_FETCH_DAYS
    start_dt = now - timedelta(days=lookback_days)
    headers = {"User-Agent": USER_AGENT}

    if warm:
        chain = [
            (
                "kp_gfz_nowcast_txt",
                lambda: _try_nowcast_txt(
                    GFZ_HP60_NOWCAST_URL,
                    headers=headers,
                    timeout=timeout,
                    max_retries=max_retries,
                    backoff_sec=backoff_sec,
                ),
            ),
            (
                "kp_gfz_json_7d",
                lambda: _try_json_api(
                    GFZ_HP60_JSON_URL,
                    start_dt=start_dt,
                    end_dt=now,
                    headers=headers,
                    timeout=timeout,
                    max_retries=max_retries,
                    backoff_sec=backoff_sec,
                ),
            ),
            (
                "kp_gfz_potsdam_json_7d",
                lambda: _try_json_api(
                    GFZ_POTSDAM_HP60_JSON_URL,
                    start_dt=start_dt,
                    end_dt=now,
                    headers=headers,
                    timeout=timeout,
                    max_retries=max_retries,
                    backoff_sec=backoff_sec,
                ),
            ),
            (
                "kp_gfz_potsdam_nowcast_txt",
                lambda: _try_nowcast_txt(
                    GFZ_POTSDAM_HP60_NOWCAST_URL,
                    headers=headers,
                    timeout=timeout,
                    max_retries=max_retries,
                    backoff_sec=backoff_sec,
                ),
            ),
        ]
    else:
        # Cold cache: seed full 60d window via JSON API first, then 30d static ASCII mirror
        chain = [
            (
                "kp_gfz_json_60d",
                lambda: _try_json_api(
                    GFZ_HP60_JSON_URL,
                    start_dt=start_dt,
                    end_dt=now,
                    headers=headers,
                    timeout=timeout,
                    max_retries=max_retries,
                    backoff_sec=backoff_sec,
                ),
            ),
            (
                "kp_gfz_potsdam_json_60d",
                lambda: _try_json_api(
                    GFZ_POTSDAM_HP60_JSON_URL,
                    start_dt=start_dt,
                    end_dt=now,
                    headers=headers,
                    timeout=timeout,
                    max_retries=max_retries,
                    backoff_sec=backoff_sec,
                ),
            ),
            (
                "kp_gfz_nowcast_txt",
                lambda: _try_nowcast_txt(
                    GFZ_HP60_NOWCAST_URL,
                    headers=headers,
                    timeout=timeout,
                    max_retries=max_retries,
                    backoff_sec=backoff_sec,
                ),
            ),
            (
                "kp_gfz_potsdam_nowcast_txt",
                lambda: _try_nowcast_txt(
                    GFZ_POTSDAM_HP60_NOWCAST_URL,
                    headers=headers,
                    timeout=timeout,
                    max_retries=max_retries,
                    backoff_sec=backoff_sec,
                ),
            ),
        ]

    def _try_ftp() -> tuple[pd.DataFrame, str | None]:
        try:
            text = _fetch_gfz_nowcast_ftp(timeout=ftp_timeout)
        except Exception as exc:
            return pd.DataFrame(columns=HP60_COLS), f"{type(exc).__name__}: {exc}"
        parsed_ftp = parse_gfz_hp60_nowcast_txt(text)
        if parsed_ftp.empty or not parsed_ftp["hp60"].notna().any():
            return pd.DataFrame(columns=HP60_COLS), "Empty or all-missing Hp60 ASCII from ftp.gfz.de"
        return parsed_ftp, None

    chain.append(("ftp_gfz_nowcast_txt", _try_ftp))

    attempts: list[str] = []
    parsed = pd.DataFrame(columns=HP60_COLS)
    chosen_source = "none"

    for source_name, fn in chain:
        cand, err = fn()
        if not cand.empty:
            parsed = cand
            chosen_source = source_name
            break
        attempts.append(f"{source_name}: {err or 'unavailable'}")

    if not parsed.empty:
        merged = _merge_hp60(existing, parsed, keep_days=KEEP_DAYS)
        _atomic_write_csv(merged, cache_path)
        return {
            "df": merged,
            "status": "OK",
            "source": chosen_source,
            "rows": len(merged),
            "throttled": False,
            "error": None,
            "attempts": attempts,
        }

    summary_err = "; ".join(attempts) if attempts else "GFZ Hp60 unavailable"
    if not existing.empty:
        return {
            "df": existing,
            "status": "CACHED",
            "source": "cache",
            "rows": len(existing),
            "throttled": False,
            "error": summary_err,
            "attempts": attempts,
        }

    return {
        "df": pd.DataFrame(columns=HP60_COLS),
        "status": "DEGRADED",
        "source": "none",
        "rows": 0,
        "throttled": False,
        "error": summary_err,
        "attempts": attempts,
    }


def main(raw_dir: Path = RAW_DIR, throttle_sec: float = 0.0) -> dict[str, Any]:
    res = fetch_gfz_hp60(raw_dir=raw_dir, throttle_sec=throttle_sec)
    extra = ""
    if res.get("attempts"):
        extra += f" | fallbacks={len(res['attempts'])}"
    if res.get("error"):
        extra += f" | note={res['error']}"
    print(f"GFZ Hp60 ingest ({res['status']}, source={res.get('source', 'unknown')}): rows={res['rows']}{extra}")
    return res


if __name__ == "__main__":
    main()
