"""Live NASA CCMC DONKI CME/FLR catalog fetcher and 32-day causal OMNI+Kp buffer manager.

Supports the keyless post-September-2026 NASA CCMC DONKI-API
(`https://ccmc.gsfc.nasa.gov/DONKI-API/get/`) with strict <=50-day query chunking,
optional IPv4 pinning during DONKI requests, bounded retries on HTTP 429,
rolling 90d CME / 30d FLR caches, and a 15-minute throttle for Render fast-ingest.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import socket
import threading
import time
from typing import Any

import pandas as pd
import requests
import urllib3.util.connection as urllib3_cn

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
DATA_DIR = BASE_DIR / "data" / "processed"

DONKI_BASE = "https://ccmc.gsfc.nasa.gov/DONKI-API/get"
MAX_CHUNK_DAYS = 50
CME_KEEP_DAYS = 92
FLR_KEEP_DAYS = 35
OMNI_30D_KEEP_DAYS = 33
DEFAULT_FAST_THROTTLE_SEC = 900.0

CME_CACHE_NAME = "live_donki_cme_90d.json"
FLR_CACHE_NAME = "live_donki_flr_30d.json"
OMNI_30D_NAME = "live_omni_30d.csv"
STATUS_FILE_NAME = ".donki_feed_status.json"

OMNI_30D_COLS = [
    "time",
    "flow_speed",
    "proton_density",
    "bt",
    "bz_gse",
    "p_dyn",
    "kp",
]

_IPV4_LOCK = threading.Lock()


@contextmanager
def _prefer_ipv4():
    """Temporarily pins urllib3 DNS resolution to IPv4 while fetching CCMC DONKI."""
    if os.getenv("PRISM_DONKI_FORCE_IPV4", "true").strip().lower() != "true":
        yield
        return
    with _IPV4_LOCK:
        orig_family = urllib3_cn.allowed_gai_family
        urllib3_cn.allowed_gai_family = lambda: socket.AF_INET
        try:
            yield
        finally:
            urllib3_cn.allowed_gai_family = orig_family


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(target)


def _atomic_write_csv(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(target)


def build_date_chunks(start_dt: date, end_dt: date, step_days: int = MAX_CHUNK_DAYS) -> list[tuple[str, str]]:
    """Splits [start_dt, end_dt] into inclusive windows guaranteed <= 60 days (default <= 50)."""
    step = max(1, min(int(step_days), 60))
    chunks: list[tuple[str, str]] = []
    cur = start_dt
    while cur <= end_dt:
        nxt = min(cur + timedelta(days=step - 1), end_dt)
        chunks.append((cur.isoformat(), nxt.isoformat()))
        cur = nxt + timedelta(days=1)
    return chunks


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _record_key(row: dict[str, Any], id_key: str) -> str:
    val = row.get(id_key)
    if isinstance(val, str) and val.strip():
        return val.strip()
    return json.dumps(row, sort_keys=True)[:120]


def _to_utc_ts(val: Any) -> pd.Timestamp:
    ts = pd.Timestamp(val)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _prune_records_by_time(
    records: list[dict[str, Any]],
    time_key: str,
    keep_days: int,
    now_utc: datetime,
) -> list[dict[str, Any]]:
    cutoff = _to_utc_ts(now_utc) - pd.Timedelta(days=keep_days)
    kept: list[tuple[pd.Timestamp, dict[str, Any]]] = []
    fallback: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        ts = pd.to_datetime(rec.get(time_key), utc=True, errors="coerce")
        if pd.isna(ts):
            fallback.append(rec)
        elif ts >= cutoff:
            kept.append((ts, rec))
    kept.sort(key=lambda item: item[0])
    return [r for _, r in kept] + fallback


def _merge_donki_records(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
    *,
    id_key: str,
    time_key: str,
    keep_days: int,
    now_utc: datetime,
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for row in existing:
        if isinstance(row, dict):
            merged[_record_key(row, id_key)] = row
    for row in incoming:
        if isinstance(row, dict):
            # Overwrite with newest DONKI revision (updated cmeAnalyses / enlilList / linkedEvents)
            merged[_record_key(row, id_key)] = row
    return _prune_records_by_time(list(merged.values()), time_key, keep_days, now_utc)


def _trim_large_donki_notes(records: list[dict[str, Any]], max_bytes: int = 3_500_000) -> str:
    """Serializes DONKI list safely under upload caps, truncating long narrative notes only if oversized."""
    raw = json.dumps(records, separators=(",", ":"))
    if len(raw.encode("utf-8")) <= max_bytes:
        return raw
    trimmed = []
    for rec in records:
        copy = dict(rec)
        if isinstance(copy.get("note"), str) and len(copy["note"]) > 240:
            copy["note"] = copy["note"][:240]
        trimmed.append(copy)
    return json.dumps(trimmed, separators=(",", ":"))


def _fetch_donki_chunk(
    session: requests.Session,
    endpoint: str,
    start_iso: str,
    end_iso: str,
    *,
    timeout: int = 25,
    max_retries: int = 3,
    backoff_sec: float = 2.0,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    url = f"{DONKI_BASE}/{endpoint}?startDate={start_iso}&endDate={end_iso}"
    last_err: str | None = None
    for attempt in range(max_retries):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 200:
                txt = resp.text.strip()
                if not txt:
                    return [], None
                parsed = json.loads(txt)
                if isinstance(parsed, list):
                    return parsed, None
                return [], f"Unexpected JSON type {type(parsed).__name__}"
            if resp.status_code == 429:
                retry_hdr = resp.headers.get("Retry-After", "").strip()
                try:
                    wait_s = min(float(retry_hdr), 12.0) if retry_hdr else backoff_sec * (attempt + 1)
                except ValueError:
                    wait_s = backoff_sec * (attempt + 1)
                last_err = f"HTTP 429 on {endpoint} ({start_iso}..{end_iso})"
                if attempt < max_retries - 1 and wait_s > 0:
                    time.sleep(wait_s)
                continue
            last_err = f"HTTP {resp.status_code} on {endpoint}"
            if attempt < max_retries - 1 and backoff_sec > 0:
                time.sleep(min(backoff_sec * 0.5 * (attempt + 1), 6.0))
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries - 1 and backoff_sec > 0:
                time.sleep(min(backoff_sec * 0.5 * (attempt + 1), 6.0))
    return None, last_err


def _fetch_endpoint_rolling(
    session: requests.Session,
    endpoint: str,
    cache_path: Path,
    *,
    id_key: str,
    time_key: str,
    cold_days: int,
    warm_days: int,
    keep_days: int,
    now_utc: datetime,
    timeout: int = 25,
    max_retries: int = 3,
    backoff_sec: float = 2.0,
    pace_sec: float = 0.25,
) -> tuple[list[dict[str, Any]], str, str | None]:
    existing = _load_json_list(cache_path)
    end_dt = now_utc.date()
    lookback = warm_days if len(existing) > 0 else cold_days
    start_dt = end_dt - timedelta(days=lookback)
    chunks = build_date_chunks(start_dt, end_dt, step_days=MAX_CHUNK_DAYS)

    fetched_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    ok_chunks = 0

    for idx, (s_iso, e_iso) in enumerate(chunks):
        rows, err = _fetch_donki_chunk(
            session,
            endpoint,
            s_iso,
            e_iso,
            timeout=timeout,
            max_retries=max_retries,
            backoff_sec=backoff_sec,
        )
        if rows is not None:
            fetched_rows.extend(rows)
            ok_chunks += 1
        elif err:
            errors.append(err)
        if idx < len(chunks) - 1 and pace_sec > 0:
            time.sleep(pace_sec)

    if ok_chunks == len(chunks):
        merged = _merge_donki_records(
            existing,
            fetched_rows,
            id_key=id_key,
            time_key=time_key,
            keep_days=keep_days,
            now_utc=now_utc,
        )
        _atomic_write_text(cache_path, _trim_large_donki_notes(merged))
        return merged, "OK", None

    if ok_chunks > 0:
        merged = _merge_donki_records(
            existing,
            fetched_rows,
            id_key=id_key,
            time_key=time_key,
            keep_days=keep_days,
            now_utc=now_utc,
        )
        _atomic_write_text(cache_path, _trim_large_donki_notes(merged))
        return merged, "CACHED", "; ".join(errors)

    if existing:
        pruned = _prune_records_by_time(existing, time_key, keep_days, now_utc)
        return pruned, "CACHED", "; ".join(errors) if errors else "Network unavailable"

    return [], "DEGRADED", "; ".join(errors) if errors else "Empty DONKI cache"


def fetch_donki_catalogs(
    raw_dir: Path = RAW_DIR,
    *,
    throttle_sec: float = 0.0,
    now_utc: datetime | None = None,
    timeout: int = 25,
    max_retries: int = 3,
    backoff_sec: float = 2.0,
    pace_sec: float = 0.25,
) -> dict[str, Any]:
    """Fetches/updates 90d CME and 30d FLR caches gracefully with optional poll throttling."""
    raw_dir = Path(raw_dir)
    now = now_utc or datetime.now(timezone.utc)
    cme_path = raw_dir / CME_CACHE_NAME
    flr_path = raw_dir / FLR_CACHE_NAME

    if throttle_sec > 0 and cme_path.is_file() and flr_path.is_file():
        newest_mtime = min(cme_path.stat().st_mtime, flr_path.stat().st_mtime)
        age_sec = max(0.0, time.time() - newest_mtime)
        if age_sec < throttle_sec:
            cme_cached = _prune_records_by_time(_load_json_list(cme_path), "startTime", CME_KEEP_DAYS, now)
            flr_cached = _prune_records_by_time(_load_json_list(flr_path), "beginTime", FLR_KEEP_DAYS, now)
            return {
                "cme": cme_cached,
                "flr": flr_cached,
                "donki_feed_status": "CACHED" if (cme_cached or cme_path.is_file()) else "DEGRADED",
                "cme_status": "CACHED",
                "flr_status": "CACHED",
                "throttled": True,
                "cache_age_sec": round(age_sec, 1),
                "error": None,
            }

    session = requests.Session()
    session.headers.update({"User-Agent": "prism-space-weather-api/cme-v1.2"})

    with _prefer_ipv4():
        cme_rows, cme_st, cme_err = _fetch_endpoint_rolling(
            session,
            "CME",
            cme_path,
            id_key="activityID",
            time_key="startTime",
            cold_days=90,
            warm_days=18,
            keep_days=CME_KEEP_DAYS,
            now_utc=now,
            timeout=timeout,
            max_retries=max_retries,
            backoff_sec=backoff_sec,
            pace_sec=pace_sec,
        )
        if pace_sec > 0:
            time.sleep(pace_sec)
        flr_rows, flr_st, flr_err = _fetch_endpoint_rolling(
            session,
            "FLR",
            flr_path,
            id_key="flrID",
            time_key="beginTime",
            cold_days=30,
            warm_days=14,
            keep_days=FLR_KEEP_DAYS,
            now_utc=now,
            timeout=timeout,
            max_retries=max_retries,
            backoff_sec=backoff_sec,
            pace_sec=pace_sec,
        )

    if cme_st == "OK" and flr_st == "OK":
        overall = "OK"
    elif "DEGRADED" in (cme_st, flr_st):
        overall = "CACHED" if (cme_st != "DEGRADED" and cme_path.is_file()) else "DEGRADED"
    else:
        overall = "CACHED"

    errs = [e for e in (cme_err, flr_err) if e]
    try:
        _atomic_write_text(
            raw_dir / STATUS_FILE_NAME,
            json.dumps(
                {
                    "donki_feed_status": overall,
                    "cme_status": cme_st,
                    "flr_status": flr_st,
                    "updated_at": now.isoformat(),
                    "error": "; ".join(errs) if errs else None,
                },
                indent=2,
            ),
        )
    except Exception:
        pass
    return {
        "cme": cme_rows,
        "flr": flr_rows,
        "donki_feed_status": overall,
        "cme_status": cme_st,
        "flr_status": flr_st,
        "throttled": False,
        "error": "; ".join(errs) if errs else None,
    }


def _read_indexed_csv(path: Path, time_col: str = "time") -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame()
    if df.empty or time_col not in df.columns:
        return pd.DataFrame()
    df[time_col] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    df = df.dropna(subset=[time_col]).copy()
    if df.empty:
        return pd.DataFrame()
    df[time_col] = df[time_col].dt.floor("1h")
    df = df.set_index(time_col).sort_index()
    return df[~df.index.duplicated(keep="last")]


def update_omni_30d_buffer(
    raw_dir: Path = RAW_DIR,
    data_dir: Path = DATA_DIR,
    *,
    keep_days: int = OMNI_30D_KEEP_DAYS,
) -> pd.DataFrame:
    """Incrementally maintains a causal 33-day hourly OMNI + observed Kp CSV buffer."""
    raw_dir = Path(raw_dir)
    data_dir = Path(data_dir)
    out_path = raw_dir / OMNI_30D_NAME

    old_df = _read_indexed_csv(out_path, "time")
    omni_live = _read_indexed_csv(data_dir / "omni_features_live.csv", "time")
    kp_live = _read_indexed_csv(raw_dir / "live_kp_observed_7d.csv", "time")

    sw_cols = ["flow_speed", "proton_density", "bt", "bz_gse", "p_dyn"]
    pieces: list[pd.DataFrame] = []
    if not old_df.empty:
        pieces.append(old_df[[c for c in OMNI_30D_COLS[1:] if c in old_df.columns]])
    if not omni_live.empty:
        pieces.append(omni_live[[c for c in sw_cols if c in omni_live.columns]])

    merged_sw = pd.DataFrame()
    for part in pieces:
        work_part = part.copy()
        for col in work_part.columns:
            work_part[col] = pd.to_numeric(work_part[col], errors="coerce")
        merged_sw = work_part.combine_first(merged_sw) if not merged_sw.empty else work_part

    # Align observed/estimated 3-hourly Kp onto hourly grid causally (forward within 3h bin only)
    if not kp_live.empty and "kp" in kp_live.columns:
        kp_series = pd.to_numeric(kp_live["kp"], errors="coerce").dropna()
        if not kp_series.empty:
            if merged_sw.empty:
                full_idx = pd.date_range(kp_series.index.min(), kp_series.index.max(), freq="1h", tz="UTC")
            else:
                min_t = min(merged_sw.index.min(), kp_series.index.min())
                max_t = max(merged_sw.index.max(), kp_series.index.max())
                full_idx = pd.date_range(min_t, max_t, freq="1h", tz="UTC")
            kp_hourly = kp_series.reindex(full_idx).ffill(limit=2)
            if merged_sw.empty:
                merged_sw = pd.DataFrame(index=kp_series.index)
            if "kp" in merged_sw.columns:
                merged_sw["kp"] = kp_hourly.reindex(merged_sw.index).combine_first(
                    pd.to_numeric(merged_sw["kp"], errors="coerce")
                )
            else:
                merged_sw["kp"] = kp_hourly.reindex(merged_sw.index)

    if merged_sw.empty:
        return pd.DataFrame(columns=OMNI_30D_COLS)

    for c in OMNI_30D_COLS[1:]:
        if c not in merged_sw.columns:
            merged_sw[c] = pd.NA

    merged_sw = merged_sw[OMNI_30D_COLS[1:]].sort_index()
    cutoff = merged_sw.index.max() - pd.Timedelta(days=keep_days)
    merged_sw = merged_sw[merged_sw.index >= cutoff]

    out = merged_sw.reset_index().rename(columns={"index": "time"})
    out["time"] = pd.to_datetime(out["time"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out = out[OMNI_30D_COLS]
    _atomic_write_csv(out, out_path)
    return out


def refresh_donki_and_omni(
    raw_dir: Path = RAW_DIR,
    data_dir: Path = DATA_DIR,
    *,
    throttle_sec: float = 0.0,
) -> dict[str, Any]:
    donki = fetch_donki_catalogs(raw_dir=raw_dir, throttle_sec=throttle_sec)
    omni_30d = update_omni_30d_buffer(raw_dir=raw_dir, data_dir=data_dir)
    donki["omni_30d_rows"] = len(omni_30d)
    return donki


def main(
    raw_dir: Path = RAW_DIR,
    data_dir: Path = DATA_DIR,
    throttle_sec: float = 0.0,
) -> dict[str, Any]:
    res = refresh_donki_and_omni(raw_dir=raw_dir, data_dir=data_dir, throttle_sec=throttle_sec)
    print(
        f"DONKI ingest ({res['donki_feed_status']}): "
        f"CME_90d={len(res['cme'])}, FLR_30d={len(res['flr'])}, OMNI_30d_rows={res['omni_30d_rows']}"
    )
    if res.get("error"):
        print(f"DONKI notice: {res['error']}")
    return res


if __name__ == "__main__":
    main()
