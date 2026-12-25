import asyncio
import base64
from collections import deque
from contextlib import asynccontextmanager
import hmac
import io
import ipaddress
import json
import math
import os
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from PIL import Image


def _is_production() -> bool:
    return os.getenv("PRISM_ENV", "development").strip().lower() == "production"


def _parse_csv_env(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default).strip()
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_allowed_origins() -> list[str]:
    origins = _parse_csv_env(
        "PRISM_ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://[::1]:3000",
    )
    # Never permit wildcard '*' CORS across operational API endpoints; strip trailing '/'
    return [o.rstrip("/") for o in origins if o and o != "*"]


def _docs_enabled() -> bool:
    default = "false" if _is_production() else "true"
    return os.getenv("PRISM_ENABLE_DOCS", default).strip().lower() == "true"


def _parse_allowed_hosts() -> list[str]:
    hosts = _parse_csv_env(
        "PRISM_ALLOWED_HOSTS",
        "localhost,127.0.0.1,testserver,*.localhost",
    )
    # Automatically allow the platform-assigned public hostname on Render / Hugging Face
    for env_var in ("RENDER_EXTERNAL_HOSTNAME", "SPACE_HOST"):
        host = os.getenv(env_var, "").strip()
        if host and host not in hosts:
            hosts.append(host)
    return hosts


def _is_api_only() -> bool:
    return os.getenv("PRISM_API_ONLY", "false").strip().lower() == "true"


def _set_worker_dispatch_state(status: str, error: str | None = None) -> None:
    with _sync_lock:
        _sync_state["ml_worker_status"] = status
        _sync_state["ml_worker_error"] = error


def _dispatch_github_ml_worker() -> str:
    """Fires a non-blocking GitHub Actions repository_dispatch when configured in API-only mode."""
    repo = os.getenv("PRISM_GH_REPO", "").strip()
    token = os.getenv("PRISM_GH_DISPATCH_TOKEN", "").strip()
    if not repo or not token:
        print("ℹ️ Skipping GitHub ML worker dispatch: PRISM_GH_REPO or PRISM_GH_DISPATCH_TOKEN unset.")
        _set_worker_dispatch_state(
            "missing_config",
            "Set PRISM_GH_REPO and PRISM_GH_DISPATCH_TOKEN on API server to trigger Keras worker.",
        )
        return "missing_config"

    _set_worker_dispatch_state("dispatching", None)

    def _post():
        try:
            resp = requests.post(
                f"https://api.github.com/repos/{repo}/dispatches",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/vnd.github+json",
                    "User-Agent": "prism-space-weather-api",
                },
                json={"event_type": "prism-sync"},
                timeout=10,
            )
            if 200 <= resp.status_code < 300:
                print(f"🚀 Dispatched GitHub ML worker ({repo}): HTTP {resp.status_code}")
                _set_worker_dispatch_state("dispatched", None)
            else:
                msg = f"GitHub API HTTP {resp.status_code}"
                print(f"⚠️ GitHub ML worker dispatch failed ({repo}): {msg}")
                _set_worker_dispatch_state("failed", msg)
        except Exception as exc:
            msg = str(exc)[:160] or "dispatch request failed"
            print(f"⚠️ GitHub ML worker dispatch error ({repo}): {msg}")
            _set_worker_dispatch_state("failed", msg)

    threading.Thread(target=_post, daemon=True).start()
    return "dispatching"


def _restore_state_bundle_if_missing() -> None:
    """Restores cached ML state from PRISM_STATE_BUNDLE_URL on cold start when outputs are missing."""
    bundle_url = os.getenv("PRISM_STATE_BUNDLE_URL", "").strip()
    if not bundle_url or (DATA_DIR / ".pipeline_complete").exists():
        return
    if not bundle_url.startswith("https://"):
        return

    def _restore():
        try:
            r = requests.get(bundle_url, timeout=20)
            if r.status_code == 200:
                payload = r.json()
                if isinstance(payload, dict) and isinstance(payload.get("files"), dict):
                    _apply_published_bundle(payload["files"])
        except Exception:
            pass

    threading.Thread(target=_restore, daemon=True).start()


def _start_background_sync_now(
    enforce_cooldown: bool = False,
    fast_only: bool = False,
) -> str:
    global _is_syncing, _last_sync_started_epoch
    use_fast = fast_only or _is_api_only()
    total_steps = PIPELINE_FAST_STEPS if use_fast else PIPELINE_TOTAL_STEPS
    cooldown = max(0, int(os.getenv("PRISM_SYNC_COOLDOWN_SEC", "60")))
    with _sync_lock:
        if _is_syncing:
            return "already_running"
        if enforce_cooldown:
            elapsed = time.monotonic() - _last_sync_started_epoch
            if _last_sync_started_epoch > 0.0 and elapsed < cooldown:
                retry_after = max(1, math.ceil(cooldown - elapsed))
                raise HTTPException(
                    status_code=429,
                    detail=f"Pipeline sync cooldown active. Retry in {retry_after}s.",
                    headers={"Retry-After": str(retry_after)},
                )
        _is_syncing = True
        _last_sync_started_epoch = time.monotonic()
        _sync_state.update({
            "running": True,
            "status": "running",
            "step": 0,
            "total_steps": total_steps,
            "current_step": "starting",
            "error": None,
            "ml_worker_status": (
                ("not_requested" if fast_only else "pending") if _is_api_only() else "local"
            ),
            "ml_worker_error": None,
        })
        threading.Thread(
            target=_run_pipeline_bg,
            kwargs={"fast_only": use_fast},
            daemon=True,
        ).start()
    return "started"


async def _periodic_sync_loop(interval_sec: int, stop_event: asyncio.Event):
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
        except asyncio.TimeoutError:
            _start_background_sync_now()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _restore_state_bundle_if_missing()
    auto_startup = os.getenv("PRISM_AUTO_SYNC_ON_STARTUP", "false").strip().lower() == "true"
    interval_sec = max(0, int(os.getenv("PRISM_AUTO_SYNC_INTERVAL_SEC", "0")))
    if auto_startup and not (DATA_DIR / ".pipeline_complete").exists():
        _start_background_sync_now()

    stop_event = asyncio.Event()
    scheduler_task = None
    if interval_sec > 0:
        scheduler_task = asyncio.create_task(_periodic_sync_loop(interval_sec, stop_event))
    try:
        yield
    finally:
        stop_event.set()
        if scheduler_task is not None:
            scheduler_task.cancel()


ALLOWED_ORIGINS = _parse_allowed_origins()
ALLOWED_HOSTS = _parse_allowed_hosts()
ENABLE_DOCS = _docs_enabled()

app = FastAPI(
    title="Space Weather Operations API",
    version="2.0.0",
    lifespan=_lifespan,
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url="/redoc" if ENABLE_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
)

app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"
SDO_DIR = RAW_DIR / "sdo"
MODELS_DIR = BASE_DIR / "models"

SDO_LAYERS = {
    "aia_193": ("latest_aia_193.jpg", "image/jpeg"),
    "hmi_mag": ("latest_hmi_mag.jpg", "image/jpeg"),
    "physics_rgb": ("latest_physics_rgb.png", "image/png"),
}

PIPELINE_TOTAL_STEPS = 14
PIPELINE_FAST_STEPS = 8
LOOPBACK_CLIENTS = {"127.0.0.1", "::1", "localhost", "testclient"}
MAX_PUBLISH_FILES = 48
MAX_PUBLISH_FILE_BYTES = 5 * 1024 * 1024

PROCESSED_PUBLISH_FILES = {
    "omni_features_live.csv",
    "kp_predictions_lead1h.csv",
    "kp_predictions_lead3h.csv",
    "kp_predictions_lead6h.csv",
    "kp_v3_2_summary.json",
    "kp_storm_alerts_3h.csv",
    "kp_storm_alerts_6h.csv",
    "kp_storm_events_3h.csv",
    "kp_storm_events_6h.csv",
    "kp_storm_events_lead_3h.csv",
    "kp_storm_events_lead_6h.csv",
    "kp_storm_alerts_operational_3h.csv",
    "kp_storm_alerts_operational_6h.csv",
    "kp_storm_alerts_fused.csv",
    "solar_flare_forecast.csv",
    "solar_flare_details.json",
    "sep_forecast.csv",
    "sep_details.json",
    "cme_forecast.csv",
    "cme_details.json",
}
RAW_PUBLISH_FILES = {
    "live_solarwind.csv",
    "live_kp_observed.csv",
    "live_kp_observed_7d.csv",
    "live_hp60_60d.csv",
    "live_xrs_hourly_14d.csv",
    "live_flares_30d.csv",
    "live_srs_30d.csv",
    "live_protons_15d.csv",
    "live_donki_cme_90d.json",
    "live_donki_flr_30d.json",
    "live_omni_30d.csv",
}
SDO_PUBLISH_FILES = {"latest_aia_193.jpg", "latest_hmi_mag.jpg", "latest_physics_rgb.png"}


def _resolve_publish_target(name: str) -> Path:
    if not isinstance(name, str) or "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=400, detail="Invalid artifact filename.")
    if name in PROCESSED_PUBLISH_FILES:
        return (DATA_DIR / name).resolve(), DATA_DIR.resolve()
    if name in RAW_PUBLISH_FILES:
        return (RAW_DIR / name).resolve(), RAW_DIR.resolve()
    if name in SDO_PUBLISH_FILES:
        return (SDO_DIR / name).resolve(), SDO_DIR.resolve()
    raise HTTPException(status_code=400, detail=f"Disallowed artifact filename: {name}")


def _apply_published_bundle(files_map: dict[str, Any]) -> list[str]:
    if not isinstance(files_map, dict) or not files_map:
        raise HTTPException(status_code=400, detail="Publish bundle must provide a non-empty 'files' map.")
    if len(files_map) > MAX_PUBLISH_FILES:
        raise HTTPException(status_code=400, detail="Publish bundle exceeds maximum file count.")

    staged: list[tuple[Path, bytes]] = []
    for name, b64_payload in files_map.items():
        if not isinstance(b64_payload, str):
            raise HTTPException(status_code=400, detail=f"Invalid payload encoding for {name}.")
        target, root = _resolve_publish_target(name)
        if not target.is_relative_to(root):
            raise HTTPException(status_code=400, detail="Invalid artifact path.")
        try:
            raw_bytes = base64.b64decode(b64_payload.encode("ascii"), validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 payload for {name}.") from exc
        if len(raw_bytes) > MAX_PUBLISH_FILE_BYTES:
            raise HTTPException(status_code=400, detail=f"Artifact {name} exceeds size cap.")
        if name.endswith(".json"):
            try:
                json.loads(raw_bytes.decode("utf-8"))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON payload for {name}.") from exc
        if name in SDO_PUBLISH_FILES:
            try:
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.verify()
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image payload for {name}.") from exc
        staged.append((target, raw_bytes))

    written: list[str] = []
    for target, raw_bytes in staged:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp")
        tmp.write_bytes(raw_bytes)
        tmp.replace(target)
        written.append(target.name)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    flag = DATA_DIR / ".pipeline_complete"
    flag.write_text("ok", encoding="utf-8")
    with _sync_lock:
        _sync_state.update({
            "running": False,
            "status": "ready",
            "step": PIPELINE_TOTAL_STEPS,
            "total_steps": PIPELINE_TOTAL_STEPS,
            "current_step": "worker-published",
            "error": None,
            "last_completed_at": datetime.now(timezone.utc).isoformat(),
        })
    return written


def _is_loopback_ip(client_ip: str) -> bool:
    if client_ip in LOOPBACK_CLIENTS:
        return True
    try:
        ip = ipaddress.ip_address(client_ip)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped.is_loopback
    return ip.is_loopback

_sync_lock = threading.Lock()
_rate_lock = threading.Lock()
_sse_lock = threading.Lock()
_rate_buckets: dict[tuple[str, str], deque[float]] = {}
_is_syncing = False
_last_sync_started_epoch: float = 0.0
_active_sse_clients = 0
_sync_state: dict[str, Any] = {
    "running": False,
    "status": "idle",
    "step": 0,
    "total_steps": PIPELINE_TOTAL_STEPS,
    "current_step": "",
    "error": None,
    "last_completed_at": None,
    "ml_worker_status": "idle",
    "ml_worker_error": None,
}


def _extract_client_ip(request: Request) -> str:
    trust_proxy = os.getenv("PRISM_TRUST_PROXY", "false").strip().lower() == "true"
    if trust_proxy:
        xff = request.headers.get("x-forwarded-for", "").strip()
        if xff:
            return xff.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def _check_rate_limit(
    bucket: str,
    client_ip: str,
    limit: int,
    window_sec: float = 60.0,
) -> tuple[bool, int]:
    now = time.monotonic()
    cutoff = now - window_sec
    key = (bucket, client_ip)
    with _rate_lock:
        if len(_rate_buckets) > 2048:
            stale = [k for k, dq in _rate_buckets.items() if not dq or dq[-1] < cutoff]
            for k in stale:
                del _rate_buckets[k]
        dq = _rate_buckets.setdefault(key, deque())
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= limit:
            retry_after = max(1, math.ceil(window_sec - (now - dq[0])))
            return False, retry_after
        dq.append(now)
    return True, 0


def _authorize_sync(request: Request | None, require_configured_token: bool = False) -> None:
    """Enforces PRISM_SYNC_TOKEN in production/remote calls, allowing loopback in local dev."""
    configured = os.getenv("PRISM_SYNC_TOKEN", "").strip()
    provided = ""
    client_ip = "unknown"
    if request is not None:
        client_ip = _extract_client_ip(request)
        api_key = request.headers.get("x-api-key", "").strip()
        auth_header = request.headers.get("authorization", "").strip()
        if api_key:
            provided = api_key
        elif auth_header.lower().startswith("bearer "):
            provided = auth_header[7:].strip()

    if configured:
        if not provided or not hmac.compare_digest(provided, configured):
            raise HTTPException(
                status_code=401,
                detail="Valid operator sync token required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return

    if require_configured_token or _is_production():
        raise HTTPException(
            status_code=403,
            detail="Endpoint disabled until PRISM_SYNC_TOKEN is configured.",
        )

    if not _is_loopback_ip(client_ip):
        raise HTTPException(
            status_code=403,
            detail="Remote pipeline sync requires PRISM_SYNC_TOKEN.",
        )


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    path = request.url.path
    if request.method != "OPTIONS":
        client_ip = _extract_client_ip(request)
        if path in ("/api/sync", "/api/ingest-fast") and request.method == "POST":
            limit = int(os.getenv("PRISM_SYNC_RATE_LIMIT_PER_MIN", "6"))
            allowed, retry = _check_rate_limit("sync", client_ip, limit, 60.0)
        else:
            limit = int(os.getenv("PRISM_RATE_LIMIT_PER_MIN", "120"))
            allowed, retry = _check_rate_limit("api", client_ip, limit, 60.0)

        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Retry shortly."},
                headers={"Retry-After": str(retry), "Cache-Control": "no-store"},
            )

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Permissions-Policy",
        "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
    )
    response.headers.setdefault("X-XSS-Protection", "0")
    response.headers.setdefault("Cache-Control", "no-store")
    if path.startswith("/api/sdo/"):
        response.headers.setdefault("Cross-Origin-Resource-Policy", "cross-origin")
    else:
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-site")

    trust_proxy = os.getenv("PRISM_TRUST_PROXY", "false").strip().lower() == "true"
    forwarded_proto = (
        request.headers.get("x-forwarded-proto", "").lower() if trust_proxy else ""
    )
    if _is_production() or request.url.scheme == "https" or forwarded_proto == "https":
        response.headers.setdefault(
            "Strict-Transport-Security",
            "max-age=31536000; includeSubDomains",
        )
    return response


def _clean_records(df: pd.DataFrame) -> list[dict]:
    """Converts a DataFrame into JSON-safe Python dicts (replacing NaN/Inf with None)."""
    if df.empty:
        return []
    clean = df.replace([float("inf"), float("-inf")], pd.NA)
    return [
        {k: (None if pd.isna(v) else v) for k, v in row.items()}
        for row in clean.to_dict(orient="records")
    ]


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if pd.isna(f) else f
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return default if pd.isna(val) else int(val)
    except (TypeError, ValueError):
        return default


def _csv_row_count(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        return len(pd.read_csv(path))
    except Exception:
        return 0


KP_V3_2_FILES = (
    "kp_v3_2_meta.json",
    "tcn_kp_v3_2_1h.keras",
    "lgbm_kp_v3_2_mean_1h.txt",
    "lgbm_kp_v3_2_q10_1h.txt",
    "lgbm_kp_v3_2_q90_1h.txt",
    "lgbm_kp_v3_2_g1_1h.txt",
    "tcn_kp_v3_2_3h.keras",
    "lgbm_kp_v3_2_mean_3h.txt",
    "lgbm_kp_v3_2_q10_3h.txt",
    "lgbm_kp_v3_2_q90_3h.txt",
    "lgbm_kp_v3_2_g1_3h.txt",
    "tcn_kp_v3_2_6h.keras",
    "lgbm_kp_v3_2_mean_6h.txt",
    "lgbm_kp_v3_2_q10_6h.txt",
    "lgbm_kp_v3_2_q90_6h.txt",
    "lgbm_kp_v3_2_g1_6h.txt",
)
KP_V2_1_FILES = (
    "omni_scaler_v2_1.json",
    "tcn_kp_forecast_3h_v2_1.keras",
    "lgbm_kp_forecast_3h_v2_1.txt",
    "lgbm_kp_q10_3h_v2_1.txt",
    "lgbm_kp_q90_3h_v2_1.txt",
    "kp_6h_v2_1_meta.json",
    "tcn_kp_forecast_6h_v2_1.keras",
    "lgbm_kp_forecast_6h_v2_1.txt",
    "lgbm_kp_q10_6h_v2_1.txt",
    "lgbm_kp_q90_6h_v2_1.txt",
)
FLARE_V4_0_FILES = (
    "sdo_flare_vision_v3.keras",
    "tcn_flare_t1_v4_0.keras",
    "lgbm_flare_t1_mx_v4_0.txt",
    "lgbm_flare_t1_x_v4_0.txt",
    "sdo_flare_meta_v4_0.json",
)
SEP_V1_2_FILES = (
    "lgbm_sep_6h_v1_2.txt",
    "lgbm_sep_24h_v1_2.txt",
    "lgbm_sep_pk_quiet_v1_2.txt",
    "lgbm_sep_pk_storm_v1_2.txt",
    "sep_meta_v1_2.json",
)
CME_V1_2_FILES = (
    "lgbm_cme_impact_v1_2.txt",
    "lgbm_cme_eta_v1_2.txt",
    "lgbm_cme_kp_v1_2.txt",
    "lgbm_cme_g1_v1_2.txt",
    "lgbm_cme_g2_v1_2.txt",
    "cme_meta_v1_2.json",
)


@app.get("/api/health")
def get_health():
    from pipeline import model_loader

    complete_flag = DATA_DIR / ".pipeline_complete"
    last_complete_iso = None
    if complete_flag.exists():
        mtime = complete_flag.stat().st_mtime
        last_complete_iso = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()

    models_present = {
        "omni_scaler": (MODELS_DIR / "omni_scaler.pkl").exists(),
        "tcn_3h": (MODELS_DIR / "tcn_kp_forecast_3h.keras").exists(),
        "tcn_6h": (MODELS_DIR / "tcn_kp_forecast_6h.keras").exists(),
        "sdo_cnn_v2": (MODELS_DIR / "sdo_flare_cnn_v2.keras").exists(),
        "sdo_meta_v2_5": (MODELS_DIR / "sdo_flare_meta_v2_5.json").exists(),
    }

    models_v2_present = {
        fname: (MODELS_DIR / fname).exists()
        for fname in (*KP_V3_2_FILES, *KP_V2_1_FILES, *FLARE_V4_0_FILES, *SEP_V1_2_FILES, *CME_V1_2_FILES)
    }

    triad_models_present = {
        "kp_v3_2": all(models_v2_present[f] for f in KP_V3_2_FILES),
        "kp_v2_1": all(models_v2_present[f] for f in KP_V2_1_FILES),
        "flare_v4_0": all(models_v2_present[f] for f in FLARE_V4_0_FILES),
        "sep_v1_2": all(models_v2_present[f] for f in SEP_V1_2_FILES),
        "cme_v1_2": all(models_v2_present[f] for f in CME_V1_2_FILES),
        "legacy_v1": all(models_present.values()),
    }

    sdo_ready = {
        layer: (SDO_DIR / fname).exists() for layer, (fname, _) in SDO_LAYERS.items()
    }

    with _sync_lock:
        sync_snapshot = dict(_sync_state)

    api_only = _is_api_only()
    models_ok = all(models_present.values()) or (
        (triad_models_present["kp_v3_2"] or triad_models_present["kp_v2_1"])
        and triad_models_present["flare_v4_0"]
        and triad_models_present["sep_v1_2"]
        and triad_models_present["cme_v1_2"]
    )
    healthy = (complete_flag.exists() or models_ok) if api_only else models_ok

    return {
        "status": "ok" if healthy else "degraded",
        "version": app.version,
        "runtime_mode": "api-only" if api_only else "full-keras",
        "model_versions": {
            "kp": model_loader.get_kp_model_version(),
            "flare": model_loader.get_flare_model_version(),
            "sep": model_loader.get_sep_model_version(),
            "cme": model_loader.get_cme_model_version(),
        },
        "sync_protected": bool(os.getenv("PRISM_SYNC_TOKEN", "").strip() or _is_production()),
        "ml_worker_configured": (
            bool(os.getenv("PRISM_GH_REPO", "").strip() and os.getenv("PRISM_GH_DISPATCH_TOKEN", "").strip())
            if api_only
            else None
        ),
        "models_present": models_present,
        "triad_models_present": triad_models_present,
        "models_v2_present": models_v2_present,
        "feeds": {
            "solarwind_rows": _csv_row_count(RAW_DIR / "live_solarwind.csv"),
            "omni_feature_rows": _csv_row_count(DATA_DIR / "omni_features_live.csv"),
            "kp_observed_rows": _csv_row_count(RAW_DIR / "live_kp_observed.csv"),
            "kp_observed_7d_rows": _csv_row_count(RAW_DIR / "live_kp_observed_7d.csv"),
            "hp60_60d_rows": _csv_row_count(RAW_DIR / "live_hp60_60d.csv"),
            "xrs_hourly_rows": _csv_row_count(RAW_DIR / "live_xrs_hourly_14d.csv"),
            "flares_30d_rows": _csv_row_count(RAW_DIR / "live_flares_30d.csv"),
            "srs_30d_rows": _csv_row_count(RAW_DIR / "live_srs_30d.csv"),
            "protons_15d_rows": _csv_row_count(RAW_DIR / "live_protons_15d.csv"),
            "omni_30d_rows": _csv_row_count(RAW_DIR / "live_omni_30d.csv"),
            "sdo_layers_ready": sdo_ready,
            "pipeline_complete": complete_flag.exists(),
            "last_pipeline_complete": last_complete_iso,
        },
        "sync_state": sync_snapshot,
    }


def _read_kp_v3_2_summary() -> dict[str, Any] | None:
    p = DATA_DIR / "kp_v3_2_summary.json"
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _kp_to_g_scale_api(kp: float) -> str:
    if kp >= 9.0:
        return "G5"
    if kp >= 8.0:
        return "G4"
    if kp >= 7.0:
        return "G3"
    if kp >= 6.0:
        return "G2"
    if kp >= 5.0:
        return "G1"
    return "G0"


@app.get("/api/status")
def get_status():
    from pipeline import model_loader

    complete_flag = DATA_DIR / ".pipeline_complete"
    state = "updating" if (_is_syncing or not complete_flag.exists()) else "ready"
    return {
        "status": state,
        "model_versions": {
            "kp": model_loader.get_kp_model_version(),
            "flare": model_loader.get_flare_model_version(),
            "sep": model_loader.get_sep_model_version(),
            "cme": model_loader.get_cme_model_version(),
        },
    }


@app.get("/api/alerts")
def get_alerts():
    alert_file = DATA_DIR / "kp_storm_alerts_fused.csv"
    latest_alert = None
    if alert_file.exists():
        df = pd.read_csv(alert_file)
        if not df.empty:
            latest_alert = _clean_records(df.tail(1))[0]

    kp_summary = None
    ks = _read_kp_v3_2_summary()
    if ks is not None:
        kp_summary = {
            "model_version": ks.get("model_version"),
            "inference_mode": ks.get("inference_mode"),
            "peak_kp_next_6h": ks.get("peak_kp_next_6h", 0.0),
            "peak_horizon_hours": ks.get("peak_horizon_hours", 3),
            "peak_window_hours": ks.get("peak_window_hours", 6),
            "peak_window_label": ks.get("peak_window_label", "Next 6h"),
            "peak_g_scale": ks.get("peak_g_scale", "G0"),
            "max_g1_prob_6h": ks.get("max_g1_prob_6h", 0.0),
            "max_g2_prob_6h": ks.get("max_g2_prob_6h", 0.0),
            "max_g3_prob_6h": ks.get("max_g3_prob_6h", 0.0),
        }

    sep_summary = None
    sep_details = DATA_DIR / "sep_details.json"
    if sep_details.exists():
        try:
            sj = json.loads(sep_details.read_text(encoding="utf-8"))
            sep_summary = {
                "alert_level": sj.get("alert_level", "LOW"),
                "current_s_scale": sj.get("current_s_scale", "S0"),
                "predicted_s_scale_24h": sj.get("predicted_s_scale_24h", "S0"),
                "s1_prob_6h": sj.get("s1_prob_6h", 0.0),
                "s1_prob_24h": sj.get("s1_prob_24h", 0.0),
            }
        except Exception:
            sep_summary = None

    payload: dict[str, Any] = {"latest_alert": latest_alert}
    if kp_summary is not None:
        payload["kp_alert"] = kp_summary
    if sep_summary is not None:
        payload["sep_alert"] = sep_summary
    return payload


@app.get("/api/telemetry")
def get_telemetry():
    feature_file = DATA_DIR / "omni_features_live.csv"
    if not feature_file.exists():
        return {"telemetry": None}
    df = pd.read_csv(feature_file)
    if df.empty:
        return {"telemetry": None}
    resp: dict[str, Any] = {"telemetry": _clean_records(df.tail(1))[0]}
    hp_path = RAW_DIR / "live_hp60_60d.csv"
    if hp_path.is_file():
        try:
            hd = pd.read_csv(hp_path)
            if not hd.empty and "hp60" in hd.columns:
                hd_v = hd.dropna(subset=["hp60"])
                if not hd_v.empty:
                    last_hp = hd_v.iloc[-1]
                    resp["hp60_latest"] = {
                        "time": str(last_hp.get("time", "")),
                        "hp60": round(_safe_float(last_hp.get("hp60"), 0.0), 2),
                    }
        except Exception:
            pass
    return resp


@app.get("/api/history")
def get_history():
    feature_file = DATA_DIR / "omni_features_live.csv"
    if not feature_file.exists():
        return {"history": []}

    df = pd.read_csv(feature_file)
    if df.empty:
        return {"history": []}
    df_24h = df.tail(24).copy()
    df_24h["time_iso"] = pd.to_datetime(df_24h["time"]).astype(str)

    records = _clean_records(df_24h[["time_iso", "flow_speed", "bz_gse", "p_dyn", "bt"]])
    return {"history": records}


@app.get("/api/forecast")
def get_forecast():
    def read_kp_meta(file_name: str) -> tuple[float, dict[str, Any], bool]:
        path = DATA_DIR / file_name
        if not path.exists():
            return 0.0, {}, False
        df = pd.read_csv(path)
        if df.empty or "kp_pred" not in df.columns:
            return 0.0, {}, False
        row = df.iloc[-1]
        val = round(_safe_float(row.get("kp_pred"), 0.0), 2)
        extra: dict[str, Any] = {}
        for col, key, digits in (
            ("kp_q10", "q10", 2),
            ("kp_q75", "q75", 2),
            ("kp_q90", "q90", 2),
            ("g1_prob", "g1_prob", 4),
            ("g2_prob", "g2_prob", 4),
            ("g3_prob", "g3_prob", 4),
        ):
            if col in df.columns and not pd.isna(row.get(col)):
                extra[key] = round(_safe_float(row.get(col), val if key.startswith("q") else 0.0), digits)
        if "model_version" in df.columns and not pd.isna(row.get("model_version")):
            extra["model_version"] = str(row.get("model_version"))
        if "inference_mode" in df.columns and not pd.isna(row.get("inference_mode")):
            extra["inference_mode"] = str(row.get("inference_mode"))
        return val, extra, True

    val_1h, meta_1h, has_1h = read_kp_meta("kp_predictions_lead1h.csv")
    val_3h, meta_3h, has_3h = read_kp_meta("kp_predictions_lead3h.csv")
    val_6h, meta_6h, has_6h = read_kp_meta("kp_predictions_lead6h.csv")

    resp: dict[str, Any] = {
        "kp_3h": val_3h,
        "kp_6h": val_6h,
    }
    if has_1h:
        resp["kp_1h"] = val_1h
        for k, out_k in (
            ("q10", "kp_1h_q10"),
            ("q75", "kp_1h_q75"),
            ("q90", "kp_1h_q90"),
            ("g1_prob", "kp_1h_g1_prob"),
            ("g2_prob", "kp_1h_g2_prob"),
            ("g3_prob", "kp_1h_g3_prob"),
            ("model_version", "kp_1h_model_version"),
        ):
            if k in meta_1h:
                resp[out_k] = meta_1h[k]

    for meta_h, prefix in ((meta_3h, "kp_3h"), (meta_6h, "kp_6h")):
        for k, suffix in (
            ("q10", "q10"),
            ("q75", "q75"),
            ("q90", "q90"),
            ("g1_prob", "g1_prob"),
            ("g2_prob", "g2_prob"),
            ("g3_prob", "g3_prob"),
            ("model_version", "model_version"),
        ):
            if k in meta_h:
                resp[f"{prefix}_{suffix}"] = meta_h[k]

    ks = _read_kp_v3_2_summary()
    if ks is not None:
        for k in (
            "peak_kp_next_6h",
            "peak_horizon_hours",
            "peak_window_hours",
            "peak_window_label",
            "peak_g_scale",
            "max_g1_prob_6h",
            "max_g2_prob_6h",
            "max_g3_prob_6h",
            "inference_mode",
            "hp60_feed_status",
            "cme_gate_active",
            "cme_in_window_prob",
        ):
            if k in ks:
                resp[k] = ks[k]
    elif has_1h or ("g1_prob" in meta_3h) or ("g1_prob" in meta_6h):
        cands = []
        if has_1h:
            cands.append((1, val_1h, meta_1h))
        if has_3h:
            cands.append((3, val_3h, meta_3h))
        if has_6h:
            cands.append((6, val_6h, meta_6h))
        if cands:
            bh, bkp, _ = max(cands, key=lambda item: (item[1], -item[0]))
            g1m = max(float(c[2].get("g1_prob", 0.0)) for c in cands)
            g2m = min(g1m, max(float(c[2].get("g2_prob", 0.0)) for c in cands))
            g3m = min(g2m, max(float(c[2].get("g3_prob", 0.0)) for c in cands))
            resp.update({
                "peak_kp_next_6h": round(bkp, 2),
                "peak_horizon_hours": bh,
                "peak_window_hours": 6,
                "peak_window_label": "Next 6h",
                "peak_g_scale": _kp_to_g_scale_api(bkp),
                "max_g1_prob_6h": round(g1m, 4),
                "max_g2_prob_6h": round(g2m, 4),
                "max_g3_prob_6h": round(g3m, 4),
            })
            if "inference_mode" in meta_3h:
                resp["inference_mode"] = meta_3h["inference_mode"]
    return resp


@app.get("/api/kp/comparison")
def get_kp_comparison():
    """Returns multi-hour PRISM +1h/+3h/+6h Kp predictions (+ quantiles/G-probs) alongside NOAA Kp bins."""
    def load_pred_series(filename: str) -> list[dict]:
        path = DATA_DIR / filename
        if not path.exists():
            return []
        df = pd.read_csv(path)
        if df.empty or "time" not in df.columns or "kp_pred" not in df.columns:
            return []
        sub = df.tail(48).copy()
        parsed_time = pd.to_datetime(sub["time"], utc=True, errors="coerce")
        sub = sub[parsed_time.notna()].copy()
        sub["time_iso"] = parsed_time[parsed_time.notna()].astype(str)
        sub["kp_pred"] = pd.to_numeric(sub["kp_pred"], errors="coerce").round(2)
        cols = ["time_iso", "kp_pred"]
        for q_col in ("kp_q10", "kp_q75", "kp_q90"):
            if q_col in sub.columns:
                sub[q_col] = pd.to_numeric(sub[q_col], errors="coerce").round(2)
                cols.append(q_col)
        for p_col in ("g1_prob", "g2_prob", "g3_prob"):
            if p_col in sub.columns:
                sub[p_col] = pd.to_numeric(sub[p_col], errors="coerce").round(4)
                cols.append(p_col)
        return _clean_records(sub[cols])

    prism_1h = load_pred_series("kp_predictions_lead1h.csv")
    prism_3h = load_pred_series("kp_predictions_lead3h.csv")
    prism_6h = load_pred_series("kp_predictions_lead6h.csv")

    issue_times = pd.to_datetime(
        [p["time_iso"] for p in (prism_1h + prism_3h + prism_6h) if p.get("time_iso")],
        utc=True,
        errors="coerce",
    ).dropna()

    noaa_rows: list[dict] = []
    noaa_path = RAW_DIR / "live_kp_observed.csv"
    if noaa_path.exists():
        df_noaa = pd.read_csv(noaa_path)
        if not df_noaa.empty and "kp" in df_noaa.columns:
            time_src = "time" if "time" in df_noaa.columns else "time_tag"
            parsed = pd.to_datetime(df_noaa[time_src], utc=True, errors="coerce")
            sub = df_noaa[parsed.notna()].copy()
            sub["_ts"] = parsed[parsed.notna()]
            sub = sub.sort_values("_ts").drop_duplicates(subset=["_ts"], keep="last")

            if len(issue_times) > 0:
                min_ts = issue_times.min()
                max_ts = issue_times.max() + pd.Timedelta(hours=6)
                sub = sub[(sub["_ts"] >= min_ts) & (sub["_ts"] <= max_ts)]
            else:
                sub = sub.tail(48)

            # Future unstarted 3h blocks marked "estimated" by SWPC forecast JSON are predictions
            if "observed" in sub.columns:
                now_utc = pd.Timestamp.now(tz="UTC")
                future_est = (sub["_ts"] > now_utc) & (
                    sub["observed"].astype(str).str.lower() == "estimated"
                )
                sub.loc[future_est, "observed"] = "predicted"

            sub["time_iso"] = sub["_ts"].astype(str)
            sub["kp"] = pd.to_numeric(sub["kp"], errors="coerce").round(2)
            cols = [c for c in ["time_iso", "kp", "observed", "noaa_scale"] if c in sub.columns]
            noaa_rows = _clean_records(sub[cols])

    fused_rows: list[dict] = []
    fused_path = DATA_DIR / "kp_storm_alerts_fused.csv"
    if fused_path.exists():
        df_fused = pd.read_csv(fused_path)
        if not df_fused.empty and "time" in df_fused.columns:
            sub = df_fused.tail(48).copy()
            sub["time_iso"] = pd.to_datetime(sub["time"], utc=True, errors="coerce").astype(str)
            cols = [
                c
                for c in ["time_iso", "storm_alert_fused", "alert_lead_category_3h", "lead_category_6h"]
                if c in sub.columns
            ]
            fused_rows = _clean_records(sub[cols])

    payload: dict[str, Any] = {
        "prism_3h": prism_3h,
        "prism_6h": prism_6h,
        "noaa_kp": noaa_rows,
        "fused_alerts": fused_rows,
    }
    if prism_1h:
        payload["prism_1h"] = prism_1h
    ks = _read_kp_v3_2_summary()
    if ks is not None:
        payload["peak_kp_next_6h"] = ks.get("peak_kp_next_6h")
        payload["peak_horizon_hours"] = ks.get("peak_horizon_hours")
        payload["peak_window_hours"] = ks.get("peak_window_hours", 6)
        payload["peak_window_label"] = ks.get("peak_window_label", "Next 6h")
        payload["peak_g_scale"] = ks.get("peak_g_scale", "G0")
        payload["max_g1_prob_6h"] = ks.get("max_g1_prob_6h")
        payload["max_g2_prob_6h"] = ks.get("max_g2_prob_6h")
        payload["max_g3_prob_6h"] = ks.get("max_g3_prob_6h")
    return payload


@app.get("/api/flare")
def get_flare_forecast():
    path = DATA_DIR / "solar_flare_forecast.csv"
    if not path.exists():
        return {"flare_probability": 0.0, "risk_level": "UNKNOWN"}
    df = pd.read_csv(path)
    if df.empty:
        return {"flare_probability": 0.0, "risk_level": "UNKNOWN"}
    row = df.iloc[-1]
    flare_prob = _safe_float(row.get("flare_probability"), 0.0)
    payload: dict[str, Any] = {
        "timestamp": str(row.get("timestamp", "")),
        "flare_probability": flare_prob,
        "cnn_vision_probability": _safe_float(row.get("cnn_vision_probability"), flare_prob),
        "risk_level": str(row.get("risk_level", "UNKNOWN")),
        "high_threshold": _safe_float(row.get("high_threshold"), 0.50),
        "mx_flares_24h": _safe_int(row.get("mx_flares_24h"), 0),
        "mx_flares_72h": _safe_int(row.get("mx_flares_72h"), 0),
        "bz_p995": _safe_float(row.get("bz_p995"), 0.0),
        "pil_shear_max": _safe_float(row.get("pil_shear_max"), 0.0),
        "goes_feed_status": str(row.get("goes_feed_status", "UNKNOWN")),
        "model_version": str(row.get("model_version", "v4.0.1-goes-xrs-monotone-sdo-hybrid")),
    }
    if "x_prob_24h" in df.columns and not pd.isna(row.get("x_prob_24h")):
        payload["x_prob_24h"] = _safe_float(row.get("x_prob_24h"), 0.0)
    if "flare_model_version" in df.columns and not pd.isna(row.get("flare_model_version")):
        payload["flare_model_version"] = str(row.get("flare_model_version"))
    if "xrs_background_class" in df.columns and not pd.isna(row.get("xrs_background_class")):
        payload["xrs_background_class"] = str(row.get("xrs_background_class"))
    if "xrs_hardness_ratio" in df.columns and not pd.isna(row.get("xrs_hardness_ratio")):
        payload["xrs_hardness_ratio"] = _safe_float(row.get("xrs_hardness_ratio"), 0.0)
    if "srs_max_mag_class" in df.columns and not pd.isna(row.get("srs_max_mag_class")):
        payload["srs_max_mag_class"] = str(row.get("srs_max_mag_class"))
    if "pil_core_area" in df.columns and not pd.isna(row.get("pil_core_area")):
        payload["pil_core_area"] = _safe_float(row.get("pil_core_area"), 0.0)
    if "pil_clean_p995" in df.columns and not pd.isna(row.get("pil_clean_p995")):
        payload["pil_clean_p995"] = _safe_float(row.get("pil_clean_p995"), 0.0)
    return payload


@app.get("/api/flare/details")
def get_flare_details():
    """Returns rich flare physics scalars, model skill metrics, logit contributions, and GOES flare log."""
    details_path = DATA_DIR / "solar_flare_details.json"
    if details_path.exists():
        try:
            return json.loads(details_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    base = get_flare_forecast()
    holdout = {}
    meta_v4_path = MODELS_DIR / "sdo_flare_meta_v4_0.json"
    meta_v25_path = MODELS_DIR / "sdo_flare_meta_v2_5.json"
    if meta_v4_path.exists():
        try:
            m4 = json.loads(meta_v4_path.read_text(encoding="utf-8"))
            holdout = m4.get("tier2_mx", {}).get("holdout_534_metrics", {})
        except Exception:
            holdout = {}
    elif meta_v25_path.exists():
        try:
            holdout = json.loads(meta_v25_path.read_text(encoding="utf-8")).get("holdout_metrics", {})
        except Exception:
            holdout = {}

    return {
        **base,
        "holdout_metrics": holdout,
        "physics": {
            "bz_p995": base.get("bz_p995", 0.0),
            "pil_core_area": base.get("pil_core_area", 0.0),
            "pil_clean_p995": base.get("pil_clean_p995", 0.0),
        },
        "persistence": {
            "mx_cnt_24h": float(base.get("mx_flares_24h", 0)),
            "mx_cnt_72h": float(base.get("mx_flares_72h", 0)),
        },
        "contributions": {},
        "recent_events": [],
    }


@app.get("/api/sep")
def get_sep_forecast():
    """Returns S-scale Solar Energetic Particle (>=10 MeV) nowcast, +6h/+24h S1+ risk, and 24h peak pfu."""
    details_path = DATA_DIR / "sep_details.json"
    if details_path.exists():
        try:
            return json.loads(details_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    csv_path = DATA_DIR / "sep_forecast.csv"
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            if not df.empty:
                return _clean_records(df.tail(1))[0]
        except Exception:
            pass

    return {
        "timestamp": "",
        "p10_current_pfu": 0.0,
        "current_s_scale": "S0",
        "s1_prob_6h": 0.0,
        "s1_prob_24h": 0.0,
        "predicted_peak_pfu_24h": 0.25,
        "predicted_s_scale_24h": "S0",
        "parker_west_conn": 0.0,
        "p10_excess_14d": 0.0,
        "alert_level": "UNKNOWN",
        "model_version": "sep_v1_2_unified_zero_keras",
    }


@app.get("/api/cme")
def get_cme_forecast():
    """Returns CME v1.2 ElEvo-DBM Earth-impact probability, ETA, conformal bounds, and peak Kp."""
    details_path = DATA_DIR / "cme_details.json"
    if details_path.exists():
        try:
            return json.loads(details_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    holdout: dict[str, Any] = {}
    meta_cme_path = MODELS_DIR / "cme_meta_v1_2.json"
    if meta_cme_path.exists():
        try:
            holdout = json.loads(meta_cme_path.read_text(encoding="utf-8")).get("holdout_metrics", {})
        except Exception:
            holdout = {}

    return {
        "timestamp": "",
        "model_version": "cme_v1_2_elevo_dbm_hybrid",
        "inference_mode": "unavailable",
        "donki_feed_status": "UNKNOWN",
        "carrington_27d_ready": False,
        "active_cme_count_7d": 0,
        "earth_directed_count": 0,
        "in_transit_count": 0,
        "arrival_window_open_count": 0,
        "active_max_impact_probability": 0.0,
        "max_impact_probability": 0.0,
        "max_impact_probability_7d": 0.0,
        "max_g1_prob_72h": 0.0,
        "max_g2_prob_72h": 0.0,
        "max_predicted_kp_72h": 0.0,
        "max_predicted_g_scale": "G0",
        "next_arrival_utc": None,
        "next_arrival_hours": None,
        "next_arrival_q10_utc": None,
        "next_arrival_q90_utc": None,
        "next_arrival_cme_id": None,
        "alert_level": "LOW",
        "advisory_label": "Corridor Clear",
        "holdout_metrics": holdout,
        "events": [],
    }


@app.get("/api/sdo/{layer}")
def get_sdo_image(layer: str):
    if layer not in SDO_LAYERS:
        raise HTTPException(
            status_code=404,
            detail="Invalid layer. Use: aia_193, hmi_mag, physics_rgb",
        )
    filename, media_type = SDO_LAYERS[layer]
    sdo_root = SDO_DIR.resolve()
    img_path = (SDO_DIR / filename).resolve()
    if not img_path.is_relative_to(sdo_root) or not img_path.is_file():
        raise HTTPException(status_code=404, detail="Requested solar imagery unavailable.")
    return FileResponse(img_path, media_type=media_type, headers={"Cache-Control": "no-store"})


def _on_pipeline_progress(step: int, total: int, step_name: str, step_status: str):
    with _sync_lock:
        _sync_state.update({
            "running": True,
            "status": "running",
            "step": step,
            "total_steps": total,
            "current_step": step_name,
            "error": None,
        })


def _run_pipeline_bg(fast_only: bool = False):
    global _is_syncing
    try:
        import run_live_pipeline

        if fast_only:
            run_live_pipeline.run_fast_ingest(progress_callback=_on_pipeline_progress)
        else:
            flag = DATA_DIR / ".pipeline_complete"
            if flag.exists():
                flag.unlink()
            run_live_pipeline.run_pipeline(progress_callback=_on_pipeline_progress)
        with _sync_lock:
            _sync_state.update({
                "running": False,
                "status": "ready",
                "step": _sync_state.get("total_steps", PIPELINE_TOTAL_STEPS),
                "current_step": "complete",
                "error": None,
                "last_completed_at": datetime.now(timezone.utc).isoformat(),
            })
    except Exception:
        traceback.print_exc()
        with _sync_lock:
            _sync_state.update({
                "running": False,
                "status": "error",
                "error": "Pipeline synchronization failed. Check server logs.",
            })
    finally:
        _is_syncing = False


@app.post("/api/sync")
def trigger_sync(request: Request = None):
    _authorize_sync(request)
    status = _start_background_sync_now(enforce_cooldown=True)
    worker_status = None
    if _is_api_only() and status == "started":
        worker_status = _dispatch_github_ml_worker()
    return {
        "status": status,
        "mode": "api-only" if _is_api_only() else "full",
        "ml_worker_status": worker_status,
    }


@app.post("/api/ingest-fast")
def trigger_fast_ingest(request: Request = None):
    """Lightweight TensorFlow-free ingestion refresh for 2-minute external cron triggers."""
    _authorize_sync(request)
    return {"status": _start_background_sync_now(enforce_cooldown=True, fast_only=True), "mode": "fast-ingest"}


@app.post("/api/internal/publish")
async def publish_worker_bundle(request: Request):
    """Receives precomputed ML artifacts from the 7 GB GitHub Actions worker."""
    _authorize_sync(request, require_configured_token=True)
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON request body.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object.")
    written = _apply_published_bundle(payload.get("files"))
    return {"status": "published", "files_written": written}


@app.get("/api/sync/stream")
async def stream_sync_progress():
    """Server-Sent Events stream reporting real-time pipeline step progress."""
    max_clients = max(1, int(os.getenv("PRISM_MAX_SSE_CLIENTS", "10")))
    global _active_sse_clients
    with _sse_lock:
        if _active_sse_clients >= max_clients:
            raise HTTPException(
                status_code=429,
                detail="Too many active telemetry progress streams.",
            )

    async def event_generator():
        global _active_sse_clients
        with _sse_lock:
            _active_sse_clients += 1
        last_sent = None
        try:
            for _ in range(120):
                with _sync_lock:
                    snapshot = dict(_sync_state)
                payload = json.dumps(snapshot)
                if payload != last_sent:
                    yield f"data: {payload}\n\n"
                    last_sent = payload
                if not snapshot["running"]:
                    break
                await asyncio.sleep(0.5)
        finally:
            with _sse_lock:
                _active_sse_clients = max(0, _active_sse_clients - 1)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
