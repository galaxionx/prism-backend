# PRISM Backend — Predictive Risk & Intelligence for Space Monitoring

> **Source-Available Proprietary Notice:** This repository is Copyright (c) 2026 Aarian Zeeshan Ahmed. All Rights Reserved. See [COPYRIGHT.md](./COPYRIGHT.md) before viewing, forking, or referencing any code, pipeline, or model artifact.

PRISM Backend is the operational inference engine and FastAPI telemetry service powering the PRISM real-time space weather console ([galaxionx/prism-web](https://github.com/galaxionx/prism-web)). It ingests live L1 solar wind, geomagnetic Kp, GOES X-ray flare, and NASA Solar Dynamics Observatory (SDO) feeds to produce calibrated +3h / +6h geomagnetic storm forecasts and 24-hour M/X-class solar flare risk assessments.

---

## System Architecture

PRISM supports both local single-node execution and a split low-memory production topology that preserves all original `.keras` models and `scikit-learn` scalers without quantization:

```text
NOAA SWPC (RTSW 1m, ACE 1h, Kp, GOES) + NASA SDO (AIA 193Å, HMI Mag)
   │
   ├──▶ Render Web Service (PRISM_API_ONLY=true, requirements-api.txt, ~120 MB RAM)
   │      • Serves FastAPI JSON endpoints, SSE /api/sync/stream, and SDO imagery
   │      • Runs 4-step fast ingest & GOES persistence calibration without TensorFlow
   │      • Dispatches GitHub Actions ML worker via repository_dispatch
   │
   └──▶ GitHub Actions Worker (.github/workflows/prism-ml-worker.yml, 7 GB RAM)
          • Restores rolling 7-day solar wind history from GitHub Release (latest-state)
          • Executes full 10-step Keras + sklearn inference pipeline
          • Publishes signed output bundle atomically to /api/internal/publish
```

---

## Machine Learning & Alerting Pipeline

### 1. Geomagnetic Storm Engine (`pipeline/predict_kp_tcn.py`)
- **Models:** Dual Temporal Convolutional Networks (`models/tcn_kp_forecast_3h.keras`, `models/tcn_kp_forecast_6h.keras`) paired with `models/omni_scaler.pkl`.
- **Sequence & Features:** 24-hour hourly sliding sequences (`MAX_OUTPUT_WINDOWS = 48`) engineered from `flow_speed`, `bz_gse` (with `bz_gsm` fallback), dynamic pressure (`p_dyn`), solar wind convective electric field (`electric_field`), and diurnal cyclic time (`hour_sin`, `hour_cos`).
- **Telemetry Continuity (`pipeline/live_ingest_noaa.py`, `pipeline/build_features.py`):**
  - Isolates NOAA primary active L1 spacecraft (`SOLAR1`) over noisy backup streams (`IMAP`/`ACE`).
  - Automatically backfills up to 7 days (`168` hours) from official NOAA `ace_swepam_1h.json` and `ace_mag_1h.json` on cold starts so full 48-hour forecast curves are immediately available.

### 2. Alert Suppression, Lead Categorization & Fusion
- `pipeline/predict_storm_alerts.py` assigns NOAA G-scale thresholds (`WATCH >= 4.0`, `WARNING >= 5.0`, `SEVERE >= 7.0`).
- `pipeline/alert_event_logic.py`, `pipeline/alert_lead_category.py`, `pipeline/alert_escalation.py`, and `pipeline/alert_fusion.py` filter single-hour noise, track event onset lead categories, apply escalation-only cooldowns, and fuse 3h/6h horizons cleanly.

### 3. Solar Flare Hybrid Engine v2.5 (`pipeline/predict_flare_cnn.py`)
- **Vision Tensor:** Constructs a 256×256×3 composite (`latest_physics_rgb.png`) from live NASA SDO AIA 193Å EUV and HMI line-of-sight magnetograms (`[AIA 193Å, |Bz|, PIL Shear]`).
- **Calibrated Fusion:** Combines `models/sdo_flare_cnn_v2.keras` logits with 10 extracted solar physics scalars and live NOAA GOES 7-day flare persistence features through `models/sdo_flare_meta_v2_5.json` (`v2.5-hybrid-calibrated`, holdout **ROC AUC `0.8097`**, **TSS `0.5471`**, calibrated high-risk threshold `0.555`).
- In API-only mode, `refresh_goes_calibration_from_cache()` updates flare probabilities from live GOES events without importing TensorFlow.

---

## FastAPI Endpoints (`api.py`)

| Endpoint | Method | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `/api/health` | `GET` | Public | Runtime mode, model presence, feed counts, sync state, and `ml_worker_configured`. |
| `/api/status` | `GET` | Public | Readiness flag (`ready` / `updating`). |
| `/api/alerts` | `GET` | Public | Latest fused storm alert tier and lead-time categories. |
| `/api/telemetry` | `GET` | Public | Latest hourly active-spacecraft solar wind & IMF reading. |
| `/api/history` | `GET` | Public | Last 24 hours of hourly telemetry (`flow_speed`, `bz_gse`, `p_dyn`, `bt`). |
| `/api/forecast` | `GET` | Public | Latest scalar `+3h` and `+6h` Kp targets. |
| `/api/kp/comparison` | `GET` | Public | Target-aligned PRISM `+3h`/`+6h` curves overlaid against NOAA 3h observed/predicted bins. |
| `/api/flare` | `GET` | Public | Current calibrated 24h M/X flare probability, CNN raw logit probability, and GOES counts. |
| `/api/flare/details` | `GET` | Public | Full physics scalars, persistence features, feature contributions, and 7-day GOES events. |
| `/api/sdo/{layer}` | `GET` | Public | Serves `aia_193`, `hmi_mag`, or `physics_rgb` images with path containment checks. |
| `/api/sync/stream` | `GET` | Public | Server-Sent Events (SSE) stream reporting step-by-step pipeline & worker dispatch progress. |
| `/api/sync` | `POST` | Token | Triggers pipeline sync (or fast ingest + GitHub ML worker dispatch in `PRISM_API_ONLY=true`). |
| `/api/ingest-fast` | `POST` | Token | Lightweight 4-step live NOAA/SDO telemetry and GOES refresh for external cron keepalives. |
| `/api/internal/publish` | `POST` | Token | Atomically installs precomputed outputs published by the GitHub Actions ML worker. |

---

## Security & Integrity Controls

- **Model Checksums:** `pipeline/model_loader.py` verifies SHA-256 digests against `models/artifact_checksums.json` before loading `.keras`, `.pkl`, or meta JSON artifacts.
- **Access & Abuse Protections:** Constant-time token verification (`hmac.compare_digest`), production fail-closed sync auth, cooldown gating (`PRISM_SYNC_COOLDOWN_SEC`), per-IP rate limiting, bounded SSE connections, strict `PRISM_ALLOWED_ORIGINS` / `PRISM_ALLOWED_HOSTS` allowlists, non-root Docker execution (`USER prism`), and strict SDO/publish filename allowlists.

---

## Local Verification Setup

> **Note:** Viewing source files is permitted for review; see [COPYRIGHT.md](./COPYRIGHT.md) regarding operational deployment or commercial restrictions.

```bash
python -m venv venv
venv\Scripts\activate      # Windows (or source venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
copy .env.example .env

# Run automated verification suite (unit, API, security, and split-worker tests)
python -m unittest discover -s tests -v

# Start local API server
uvicorn api:app --host 127.0.0.1 --port 8000
```

### Production Split Deployment Files
- `Dockerfile` & `requirements-api.txt` — Minimal FastAPI + NumPy/Pandas image (`RENDER` free tier, zero TensorFlow).
- `requirements-docker.txt` — Full TensorFlow + scikit-learn runner dependencies for `.github/workflows/prism-ml-worker.yml`.
- `render.yaml` — Declarative Render Docker blueprint (`PRISM_API_ONLY=true`).
- `scripts/publish_bundle.py` — Executes full local/CI pipeline and publishes artifacts to `/api/internal/publish` plus `latest-state.json`.
- `.env.example` — Documented configuration keys (`PRISM_ENV`, `PRISM_SYNC_TOKEN`, `PRISM_ALLOWED_ORIGINS`, `PRISM_STATE_BUNDLE_URL`, `PRISM_GH_REPO`, `PRISM_GH_DISPATCH_TOKEN`).

---

## Scientific Disclaimer & License

Forecasts are experimental research outputs for informational situational awareness and should be cross-checked against official advisories from NOAA SWPC. Live telemetry and imagery originate from NOAA SWPC and NASA SDO public feeds.

Copyright (c) 2026 Aarian Zeeshan Ahmed. All Rights Reserved. See [COPYRIGHT.md](./COPYRIGHT.md).
