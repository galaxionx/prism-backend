<p align="center">
  <img src="docs/images/prism-logo.png" alt="PRISM — Predictive Risk & Intelligence for Space Monitoring" width="280" />
</p>

<h1 align="center">PRISM Backend — Predictive Risk &amp; Intelligence for Space Monitoring</h1>

<p align="center">
  Operational <strong>Tri-Threat (NOAA G / R / S)</strong> Inference Engine &amp; Split-Compute FastAPI Service
</p>

> **Source-Available Proprietary Notice:** This repository is Copyright (c) 2026 Aarian Zeeshan Ahmed. All Rights Reserved. See [COPYRIGHT.md](./COPYRIGHT.md) before viewing, forking, or referencing any code, pipeline, or model artifact.

PRISM Backend is the operational **Tri-Threat (NOAA G / R / S)** inference engine and FastAPI telemetry service powering the PRISM real-time space weather console ([galaxionx/prism-web](https://github.com/galaxionx/prism-web)). It ingests live NOAA SWPC L1 solar wind, geomagnetic Kp, GOES XRS/Flare/SRS/Proton streams, and NASA Solar Dynamics Observatory (SDO) imagery to serve calibrated **Kp v2.1** (`+3h` / `+6h` G-scale + conformal bounds), **Flare v4.0.1** (`24h` M+ & X-class R-scale), and **SEP v1.2** (`>=10 MeV` S-scale radiation storm) forecasts.

<p align="center">
  <img src="docs/images/cosmos-corridor.jpg" alt="PRISM Sun–L1–Earth Space Weather Forecasting Corridor" width="100%" />
</p>

---

## System Architecture

PRISM supports both full local ML execution and a split low-memory cloud topology that preserves exact Keras + LightGBM fidelity on GitHub Actions while keeping the live Render API ultra-lean (`<150 MB RAM`):

<p align="center">
  <img src="docs/images/architecture-split.png" alt="PRISM Split-Compute Production Topology — Zero-TF Render Edge API + 7 GB GitHub Actions ML Worker" width="100%" />
</p>

<details>
<summary>Plain-text topology &amp; dataflow overview</summary>

```text
NOAA SWPC (RTSW 1m, ACE 1h, Kp 7d, GOES XRS 7d, Flares, SRS, >=10 MeV Protons)
   + NASA SDO (AIA 193Å, HMI Mag)
   │
   ├──▶ Render Web Service (PRISM_API_ONLY=true, requirements-api.txt, <150 MB RAM)
   │      • Serves FastAPI JSON endpoints, SSE /api/sync/stream, and SDO imagery
   │      • Bakes 4 lightweight models/*.json metadata contracts (zero TF/LightGBM/sklearn)
   │      • Runs 5-step fast ingest + pure-NumPy Flare v4.0.1 LR & SEP v1.2 LR/Ridge heads
   │      • Dispatches GitHub Actions ML worker via repository_dispatch
   │
   └──▶ GitHub Actions Worker (.github/workflows/prism-ml-worker.yml, 7 GB RAM)
          • Restores rolling multi-day raw buffers from GitHub Release (latest-state)
          • Downloads 16 binary weights (.keras + LightGBM .txt) from Release models-v2
          • Verifies SHA-256 checksums across all 25 artifacts via pipeline/model_loader.py
          • Executes full 11-step Kp v2.1 + Flare v4.0.1 + SEP v1.2 inference pipeline
          • Publishes signed bundle (26 files) atomically to POST /api/internal/publish
```

</details>

### Live Console Output (`galaxionx/prism-web`)

<p align="center">
  <img src="docs/images/dashboard-live.png" alt="PRISM Live Tri-Threat Mission Control Console" width="100%" />
</p>

---

## Machine Learning & Alerting Pipeline

<p align="center">
  <img src="docs/images/triad-models-spec.png" alt="PRISM Tri-Threat Forecasting Suite — Kp v2.1, Flare v4.0.1, SEP v1.2" width="100%" />
</p>

### 1. Geomagnetic Storm Engine — `Kp v2.1` (`pipeline/predict_kp_v2.py`)
- **Models & Features:** Pairs dual quantile TCN-BiGRU networks (`tcn_kp_forecast_3h_v2_1.keras`, `tcn_kp_forecast_6h_v2_1.keras`) with 6 LightGBM mean, P10, and P90 boosters (`lgbm_kp_*_v2_1.txt`) using 24-hour × **26** causal solar-wind/Newell/diurnal/Kp-lag sequences (`models/omni_scaler_v2_1.json`) and `(N, 182)` tabular slices (`seq_to_tabular`).
- **Conformal Stacking & Anti-Leakage:** Fuses neural and tree predictions via a smooth logistic regime-gated stacker (`apply_regime_stacker`) and applies split-conformal calibration pads (`kp_6h_v2_1_meta.json`), guaranteeing monotonic intervals `0 <= kp_q10 <= kp_pred <= kp_q90 <= 9`. Excludes NOAA `"predicted"` Kp bins from causal history; falls back to legacy v1 (`predict_kp_tcn.py`) when `PRISM_KP_MODEL_VERSION=v1`.
- **Telemetry Buffers (`pipeline/live_ingest_noaa.py`, `pipeline/build_features.py`):**
  - Isolates NOAA primary active L1 spacecraft (`SOLAR1`) over noisy backup streams and backfills up to 7 days (`168h`) from `ace_swepam_1h.json` / `ace_mag_1h.json`.
  - Maintains rolling buffers for `live_kp_observed_7d.csv`, `live_xrs_hourly_14d.csv` (`0.05-0.4nm` & `0.1-0.8nm` with `1.0x` unscaled GOES-R fluxes), `live_flares_30d.csv` (`B/C/M/X`), `live_srs_30d.csv` (McIntosh & `Beta-Gamma-Delta` summaries), and `live_protons_15d.csv` (`>=10 MeV` integral flux).

### 2. Alert Suppression, Lead Categorization & Fusion
- `pipeline/predict_storm_alerts.py` assigns NOAA G-scale thresholds (`WATCH >= 4.0`, `WARNING >= 5.0`, `SEVERE >= 7.0`).
- `pipeline/alert_event_logic.py`, `pipeline/alert_lead_category.py`, `pipeline/alert_escalation.py`, and `pipeline/alert_fusion.py` filter transient single-hour spikes, classify onset lead windows, enforce escalation-only cooldowns, and fuse `+3h`/`+6h` alert tiers.

### 3. Solar Flare Engine — `Flare v4.0.1` (`pipeline/predict_flare_v4.py`)
- **Hybrid Architecture:** Combines multi-input **Vision v3** (`sdo_flare_vision_v3.keras` ingesting `[224x224]` disk RGB + top-3 `[64x64]` NMS active-region crops alongside 19 flux-gated scalars including `pil_core_area`, `pil_clean_p995`, `bz_p995`) with a `14 × 57` 7-day Tier-1 sequence (TCN-BiGRU `tcn_flare_t1_v4_0.keras`, LightGBM `lgbm_flare_t1_mx_v4_0.txt`/`_x_v4_0.txt`, and Logistic Regression) fused through monotone-anchored Tier-2 residuals (`models/sdo_flare_meta_v4_0.json`).
- **Holdout Skill & Fallbacks:** Verified on 534-day holdout (**M+ ROC AUC `0.8436`**, **PR AUC `0.9406`**, **TSS `0.5305`**; X-class ROC AUC `0.8153` all-days / `0.7437` 534-day). Falls back gracefully with zeroed SDO residuals (`Sz = 0`) during SDO feed outages, runs pure-NumPy Tier-1 LR via `refresh_goes_calibration_from_cache()` on Render fast-ingest, and supports `PRISM_FLARE_MODEL_VERSION=v2_5`.

### 4. Radiation Storm Engine — `SEP v1.2` (`pipeline/predict_sep_v1.py`)
- **Unified Zero-Keras Forecaster:** Engineers **52** causal features (`models/sep_meta_v1_2.json`) spanning unclamped `>=10 MeV` proton flux (`0.05 pfu` floor), 14-day proton excess (`p10_excess_14d`), hourly GOES XRS fluency and hardness, L1 solar wind shock indicators, flare recency decays, and Parker-spiral West-Limb active-region connectivity.
- **Worker vs API-Only Execution:** Blends 4 LightGBM boosters (`lgbm_sep_6h_v1_2.txt`, `lgbm_sep_24h_v1_2.txt`, `lgbm_sep_pk_quiet_v1_2.txt`, `lgbm_sep_pk_storm_v1_2.txt`) with pure-NumPy Logistic/Ridge heads in Worker mode (`ml-worker-blend`, `+6h` holdout **ROC AUC `0.9838`**, **TSS `0.9088`**; `+24h` **ROC AUC `0.9249`**, **TSS `0.7385`**), and runs pure-NumPy LR/Ridge directly during Render fast-ingest (`api-only-numpy`). Outputs Law-of-Total-Expectation continuous `predicted_peak_pfu_24h`, NOAA `S0`–`S5` scale, and `LOW`/`WATCH`/`WARNING`/`SEVERE` alert tiers.

---

## FastAPI Endpoints (`api.py`)

| Endpoint | Method | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `/api/health` | `GET` | Public | Runtime mode, `model_versions` (`kp`/`flare`/`sep`), `triad_models_present`, feed row counts, sync state, and `ml_worker_configured`. |
| `/api/status` | `GET` | Public | Pipeline readiness flag (`ready` / `updating`). |
| `/api/alerts` | `GET` | Public | Latest fused geomagnetic alert tier, lead categories, and embedded `sep_alert` summary. |
| `/api/telemetry` | `GET` | Public | Latest hourly active-spacecraft solar wind & IMF reading. |
| `/api/history` | `GET` | Public | Last 24 hours of hourly telemetry (`flow_speed`, `bz_gse`, `p_dyn`, `bt`). |
| `/api/forecast` | `GET` | Public | Latest `+3h` / `+6h` Kp forecasts, `kp_3h_q10`/`q90`, `kp_6h_q10`/`q90`, and model versions. |
| `/api/kp/comparison` | `GET` | Public | Target-aligned `+3h`/`+6h` Kp series (with P10–P90 quantiles) overlaid on NOAA 3h observed/predicted bins. |
| `/api/flare` | `GET` | Public | Calibrated 24h M+ and `x_prob_24h` X-class flare probabilities, `xrs_background_class`, `srs_max_mag_class`, `pil_core_area`, and GOES counts. |
| `/api/flare/details` | `GET` | Public | Full physics/persistence scalars, Tier-1 feature contributions, holdout metrics, and 7-day GOES M/X events. |
| `/api/sep` | `GET` | Public | Current `>=10 MeV` proton flux (`pfu`), NOAA S-scale, `+6h`/`+24h` S1+ probabilities, 24h peak `pfu`, and Parker connectivity. |
| `/api/sdo/{layer}` | `GET` | Public | Serves `aia_193`, `hmi_mag`, or `physics_rgb` images with strict path containment checks. |
| `/api/sync/stream` | `GET` | Public | Server-Sent Events (SSE) stream reporting step-by-step pipeline & worker dispatch progress. |
| `/api/sync` | `POST` | Token | Triggers pipeline sync (or 5-step fast ingest + GitHub ML worker dispatch in `PRISM_API_ONLY=true`). |
| `/api/ingest-fast` | `POST` | Token | Lightweight 5-step NOAA/SDO telemetry and pure-NumPy Flare + SEP refresh for scheduled keepalives. |
| `/api/internal/publish` | `POST` | Token | Atomically installs precomputed triad outputs (`MAX_PUBLISH_FILES = 40`) from the GitHub Actions ML worker. |

---

## Weight Hosting, Security & Integrity Controls

- **Model Distribution & Mandatory SHA-256 (`pipeline/model_loader.py`):** Metadata contracts (`models/*.json`) are tracked directly in Git and baked into Docker (`.gitattributes` enforces `-text` on `models/*.json` to preserve exact byte digests across Windows/Linux). Binary weights (`16` `.keras` + LightGBM `.txt` files) are hosted on GitHub Release `models-v2` and resolved lazily in ML Worker mode via `PRISM_MODEL_BASE_URL` → `GH_PAT` → `GITHUB_TOKEN` → public GitHub Release URL, then verified against `models/artifact_checksums.json` and subsystem manifests (`kp_v2_1_checksums.json`, `flare_v4_0_checksums.json`, `sep_v1_2_checksums.json`).
- **API & Runtime Hardening:** Constant-time token verification (`hmac.compare_digest`), production fail-closed sync auth, cooldown gating (`PRISM_SYNC_COOLDOWN_SEC`), per-IP rate limiting, bounded SSE connections, strict `PRISM_ALLOWED_ORIGINS` / `PRISM_ALLOWED_HOSTS` allowlists, and non-root Docker execution (`USER prism`).

---

## Local Verification Setup

> **Note:** Viewing source files is permitted for review; see [COPYRIGHT.md](./COPYRIGHT.md) regarding operational deployment or commercial restrictions.

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows (or source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
pip install pytest httpx
copy .env.example .env

# Run full automated verification suite (37 unit, API, security, split-worker, and triad tests)
pytest -v tests

# Start local API server
uvicorn api:app --host 127.0.0.1 --port 8000
```

### Deployment Files & Configuration
- `Dockerfile`, `.dockerignore`, & `requirements-api.txt` — Minimal FastAPI + NumPy/Pandas image (`Render` free tier; tracks `models/*.json` only, zero TensorFlow/LightGBM/sklearn).
- `requirements-docker.txt` — Full TensorFlow CPU + LightGBM + scikit-learn dependencies for `.github/workflows/prism-ml-worker.yml`.
- `render.yaml` — Declarative Render Docker blueprint (`PRISM_API_ONLY=true`).
- `scripts/publish_bundle.py` — Runs the full pipeline and publishes outputs to `/api/internal/publish` plus `latest-state.json`.
- `.env.example` — Core server configuration (`PRISM_ENV`, `PRISM_SYNC_TOKEN`, `PRISM_ALLOWED_ORIGINS`, `PRISM_STATE_BUNDLE_URL`, `PRISM_GH_REPO`, `PRISM_GH_DISPATCH_TOKEN`). Optional model overrides supported by `model_loader.py`: `PRISM_KP_MODEL_VERSION` (`v2_1`/`v1`), `PRISM_FLARE_MODEL_VERSION` (`v4_0`/`v2_5`), `PRISM_SEP_MODEL_VERSION` (`v1_2`/`off`), `PRISM_MODEL_RELEASE_TAG`, and `PRISM_MODEL_BASE_URL`.

---

## Scientific Disclaimer & License

Forecasts are experimental research outputs for informational situational awareness and should be cross-checked against official advisories from NOAA SWPC. Live telemetry and imagery originate from NOAA SWPC and NASA SDO public feeds.

Copyright (c) 2026 Aarian Zeeshan Ahmed. All Rights Reserved. See [COPYRIGHT.md](./COPYRIGHT.md).
