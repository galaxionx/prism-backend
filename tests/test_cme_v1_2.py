"""Unit and integration tests for PRISM Model #5 (CME v1.2 — cme_v1_2_elevo_dbm_hybrid)."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import api
from pipeline import fetch_donki_cme, model_loader, predict_cme_v1
from scripts import publish_bundle


def _run_coro(coro):
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


def _make_synthetic_omni(anchor: pd.Timestamp, *, hours: int = 120) -> pd.DataFrame:
    idx = pd.date_range(end=anchor, periods=hours, freq="1h", tz="UTC")
    n = len(idx)
    return pd.DataFrame(
        {
            "time": idx.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "flow_speed": np.linspace(380.0, 440.0, n),
            "proton_density": np.full(n, 6.0),
            "bt": np.full(n, 6.5),
            "bz_gse": np.full(n, -2.5),
            "p_dyn": np.full(n, 1.8),
            "kp": np.full(n, 2.3),
        }
    )


def _sample_cme_records(anchor: pd.Timestamp, *, with_enlil: bool = False) -> tuple[list[dict], list[dict]]:
    t_early = (anchor - pd.Timedelta(hours=28)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_fast = (anchor - pd.Timedelta(hours=14)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_miss = (anchor - pd.Timedelta(hours=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_flr = (anchor - pd.Timedelta(hours=14, minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")

    enlil = (
        [
            {
                "estimatedShockArrivalTime": (anchor + pd.Timedelta(hours=18)).strftime("%Y-%m-%dT%H:%MZ"),
                "isEarthGB": False,
                "kp_18": 6,
                "kp_90": 7,
                "kp_135": 7,
                "kp_180": 6,
            }
        ]
        if with_enlil
        else []
    )

    cme_raw = [
        {
            "activityID": "2026-12-01T12:00:00-CME-001",
            "startTime": t_early,
            "cmeAnalyses": [
                {
                    "isMostAccurate": True,
                    "speed": 480.0,
                    "halfAngle": 35.0,
                    "latitude": 4.0,
                    "longitude": 8.0,
                    "type": "C",
                    "time21_5": (anchor - pd.Timedelta(hours=22)).strftime("%Y-%m-%dT%H:%MZ"),
                }
            ],
            "linkedEvents": [],
        },
        {
            "activityID": "2026-12-02T02:00:00-CME-002",
            "startTime": t_fast,
            "cmeAnalyses": [
                {
                    "isMostAccurate": True,
                    "speed": 1450.0,
                    "halfAngle": 55.0,
                    "latitude": 2.0,
                    "longitude": 12.0,
                    "type": "R",
                    "time21_5": (anchor - pd.Timedelta(hours=11)).strftime("%Y-%m-%dT%H:%MZ"),
                    "enlilList": enlil,
                }
            ],
            "linkedEvents": [{"activityID": "2026-12-02T01:30:00-FLR-001"}],
        },
        {
            "activityID": "2026-12-02T06:00:00-CME-003",
            "startTime": t_miss,
            "cmeAnalyses": [
                {
                    "isMostAccurate": True,
                    "speed": 520.0,
                    "halfAngle": 18.0,
                    "latitude": -32.0,
                    "longitude": -78.0,
                    "type": "S",
                }
            ],
            "linkedEvents": [],
        },
    ]
    flr_raw = [
        {
            "flrID": "2026-12-02T01:30:00-FLR-001",
            "beginTime": t_flr,
            "peakTime": (anchor - pd.Timedelta(hours=14, minutes=10)).strftime("%Y-%m-%dT%H:%MZ"),
            "endTime": (anchor - pd.Timedelta(hours=13, minutes=40)).strftime("%Y-%m-%dT%H:%MZ"),
            "classType": "X2.1",
        }
    ]
    return cme_raw, flr_raw


class TestCmeV12(unittest.TestCase):
    def test_all_31_checksums_verified_and_tamper_detected(self):
        mdir = BASE_DIR / "models"
        art = json.loads((mdir / "artifact_checksums.json").read_text(encoding="utf-8"))
        cme_cs = json.loads((mdir / "cme_v1_2_checksums.json").read_text(encoding="utf-8"))

        self.assertGreaterEqual(len(art), 31)
        self.assertEqual(len(cme_cs), 6)
        self.assertEqual(
            cme_cs["cme_meta_v1_2.json"],
            "cbc1170716089917539bda273eba69d6fde5783f09ad84bbc8ca72f261ab0c4e",
        )

        for fname, expected in art.items():
            p = mdir / fname
            self.assertTrue(p.exists(), f"Missing artifact: {fname}")
            self.assertTrue(model_loader.verify_artifact_sha256(p, mdir / "artifact_checksums.json"))
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), expected)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_booster = tdir / "lgbm_cme_impact_v1_2.txt"
            fake_booster.write_bytes(b"tampered-booster-weights")
            manifest = tdir / "cme_v1_2_checksums.json"
            manifest.write_text(json.dumps(cme_cs), encoding="utf-8")
            with self.assertRaises(ValueError):
                model_loader.verify_artifact_sha256(fake_booster, manifest)

            # Verify ensure_artifact downloads via model_loader and enforces SHA-256
            payload = (mdir / "lgbm_cme_g1_v1_2.txt").read_bytes()
            dl_target = tdir / "lgbm_cme_g1_v1_2.txt"

            def _fake_download(model_name, out_path, **_kw):
                out_path.write_bytes(payload)

            with patch.object(model_loader, "download_model", side_effect=_fake_download) as mock_dl:
                resolved = model_loader.ensure_artifact("lgbm_cme_g1_v1_2.txt", models_dir=tdir, manifest_path=manifest)
                mock_dl.assert_called_once()
                self.assertEqual(resolved, dl_target)

    def test_elevo_dbm_math_and_feature_contract_parity(self):
        meta = predict_cme_v1.load_cme_meta()
        self.assertEqual(meta["model_version"], "cme_v1_2_elevo_dbm_hybrid")
        self.assertEqual(len(meta["impact_head"]["features"]), 53)
        self.assertEqual(len(meta["eta_head"]["features"]), 36)
        self.assertEqual(len(meta["kp_head"]["features"]), 40)
        self.assertEqual(
            meta["kp_head"]["features"][-2:],
            ["pred_eta_t1_hrs", "pred_v_avg_kms"],
        )

        # Verify pure-NumPy Newton-Raphson solver matches analytical Vrsnak DBM equation to < 1e-4h
        au_km = float(meta["constants"]["au_km"])
        r_sun = float(meta["constants"]["r_sun_km"])
        d_km = au_km - 21.5 * r_sun

        v_arr = np.array([350.0, 400.0, 1200.0, 2400.0])
        w_arr = np.array([420.0, 400.0, 400.0, 380.0])
        g_arr = np.array([0.2, 0.2, 0.25, 0.15])
        t_hrs, v1au = predict_cme_v1.dbm_fast_vec(v_arr, w_arr, g_arr, au_km=au_km, r_sun_km=r_sun, r0_rsun=21.5)
        self.assertTrue(np.all(np.isfinite(t_hrs)) and np.all(np.isfinite(v1au)))

        for v0, w0, g_e7, th in zip(v_arr, w_arr, g_arr, t_hrs):
            t_s = float(th) * 3600.0
            g = float(g_e7) * 1e-7
            dv = v0 - w0
            if abs(dv) < 1e-3:
                resid = (w0 * t_s - d_km) / w0 / 3600.0
            else:
                sgn = 1.0 if dv > 0 else -1.0
                resid = (w0 * t_s + sgn / g * math.log(1.0 + g * abs(dv) * t_s) - d_km) / w0 / 3600.0
            self.assertLess(abs(resid), 1e-4)

        # Verify Carrington 27d fallback (<26d -> False) vs populated (>=26d -> True)
        anchor = pd.Timestamp("2026-12-03T00:00:00Z")
        cme_raw, flr_raw = _sample_cme_records(anchor)
        parsed = predict_cme_v1.parse_donki_cmes(cme_raw, flr_raw)
        self.assertEqual(len(parsed), 3)

        short_omni, ready_short = predict_cme_v1._prepare_omni_hourly(_make_synthetic_omni(anchor, hours=96))
        self.assertFalse(ready_short)
        feat_short = predict_cme_v1.build_cme_features(parsed, short_omni, meta)
        self.assertEqual(list(feat_short.columns), meta["impact_head"]["features"])
        self.assertFalse(feat_short.isna().any().any())
        # Fast halo CME (CME-002) launches 14h after slow CME-001 -> in_flight_cnt == 1, will_overtake == 1
        self.assertEqual(float(feat_short.loc[1, "in_flight_cnt"]), 1.0)
        self.assertEqual(float(feat_short.loc[1, "will_overtake"]), 1.0)

        long_omni_df = _make_synthetic_omni(anchor, hours=720)
        # Stamp distinctive Carrington wind speed around t_start - 606h to verify exact lookup
        t_c27_target = (pd.Timestamp(cme_raw[1]["startTime"]) - pd.Timedelta(hours=606)).floor("1h")
        long_omni_ts = pd.to_datetime(long_omni_df["time"], utc=True)
        mask_c27 = (long_omni_ts >= t_c27_target - pd.Timedelta(hours=24)) & (long_omni_ts <= t_c27_target)
        long_omni_df.loc[mask_c27, "flow_speed"] = 615.0
        long_omni, ready_long = predict_cme_v1._prepare_omni_hourly(long_omni_df)
        self.assertTrue(ready_long)
        feat_long = predict_cme_v1.build_cme_features(parsed, long_omni, meta)
        self.assertGreater(float(feat_long.loc[1, "w_c27_48h"]), 500.0)

    def test_worker_blend_and_api_only_numpy_parity_plus_enlil_tier2(self):
        anchor = pd.Timestamp("2026-12-03T00:00:00Z")
        omni_df = _make_synthetic_omni(anchor, hours=120)
        cme_t1, flr_t1 = _sample_cme_records(anchor, with_enlil=False)
        cme_t2, _ = _sample_cme_records(anchor, with_enlil=True)

        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            raw = Path(tmp) / "raw"

            res_worker = predict_cme_v1.run_cme(
                use_lgbm=True,
                cme_raw_override=cme_t1,
                flr_raw_override=flr_t1,
                omni_df_override=omni_df,
                now_utc=anchor,
                data_dir=proc,
                raw_dir=raw,
            )
            res_numpy = predict_cme_v1.run_cme(
                use_lgbm=False,
                cme_raw_override=cme_t1,
                flr_raw_override=flr_t1,
                omni_df_override=omni_df,
                now_utc=anchor,
                data_dir=proc,
                raw_dir=raw,
            )
            res_tier2 = predict_cme_v1.run_cme(
                use_lgbm=True,
                cme_raw_override=cme_t2,
                flr_raw_override=flr_t1,
                omni_df_override=omni_df,
                now_utc=anchor,
                data_dir=proc,
                raw_dir=raw,
            )

            self.assertEqual(res_worker["inference_mode"], "ml-worker-blend")
            self.assertEqual(res_numpy["inference_mode"], "api-only-numpy")
            self.assertTrue((proc / "cme_details.json").is_file())
            self.assertTrue((proc / "cme_forecast.csv").is_file())

            for r in (res_worker, res_numpy, res_tier2):
                self.assertEqual(r["model_version"], "cme_v1_2_elevo_dbm_hybrid")
                self.assertGreaterEqual(r["earth_directed_count"], 1)
                self.assertIn(r["alert_level"], {"LOW", "WATCH", "WARNING", "SEVERE"})
                self.assertTrue(json.dumps(r, allow_nan=False))

            ev_t1 = next(e for e in res_worker["events"] if e["cme_id"].endswith("CME-002"))
            ev_np = next(e for e in res_numpy["events"] if e["cme_id"].endswith("CME-002"))
            ev_t2 = next(e for e in res_tier2["events"] if e["cme_id"].endswith("CME-002"))
            ev_miss = next(e for e in res_worker["events"] if e["cme_id"].endswith("CME-003"))

            self.assertEqual(ev_t1["eta_mode"], "tier1_zero_enlil")
            self.assertIsNone(ev_t1["eta_tier2_hrs"])
            self.assertEqual(ev_t1["parent_flare_class"], "X2.1")
            self.assertGreater(ev_t1["impact_probability"], 0.45)
            self.assertGreater(ev_np["impact_probability"], 0.45)
            self.assertLess(ev_miss["impact_probability"], 0.15)
            self.assertEqual(ev_miss["status"], "OFF_TARGET")

            # Verify exact Tier-2 zero-intercept ENLIL consensus formula
            self.assertEqual(ev_t2["eta_mode"], "tier2_enlil_consensus")
            expected_t2 = max(14.0, min(144.0, 0.57 * ev_t2["enlil_eta_hrs"] + 0.43 * ev_t2["eta_tier1_hrs"]))
            self.assertAlmostEqual(ev_t2["eta_tier2_hrs"], expected_t2, places=1)
            self.assertAlmostEqual(ev_t2["eta_used_hrs"], expected_t2, places=1)
            self.assertEqual(ev_t2["eta_tier1_hrs"], ev_t1["eta_tier1_hrs"])

    def test_api_only_numpy_subprocess_has_zero_heavy_ml_imports(self):
        code = (
            "import sys, tempfile; from pathlib import Path; "
            "import api, run_live_pipeline; "
            "from pipeline import fetch_donki_cme, predict_cme_v1; "
            "d = Path(tempfile.mkdtemp()); raw = d / 'raw'; proc = d / 'proc'; raw.mkdir(); proc.mkdir(); "
            "(raw / 'live_donki_cme_90d.json').write_text('[]', encoding='utf-8'); "
            "(raw / 'live_donki_flr_30d.json').write_text('[]', encoding='utf-8'); "
            "ok = predict_cme_v1.refresh_cme_fast_ingest(data_dir=proc, raw_dir=raw, throttle_sec=900); "
            "assert ok and (proc / 'cme_details.json').exists(); "
            "banned = {'lightgbm', 'tensorflow', 'sklearn', 'scipy'}; "
            "leaked = banned.intersection(sys.modules); "
            "assert not leaked, f'Heavy imports leaked: {leaked}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_donki_chunking_429_fallback_warm_merge_and_throttle(self):
        chunks = fetch_donki_cme.build_date_chunks(
            datetime(2026, 9, 4, tzinfo=timezone.utc).date(),
            datetime(2026, 12, 3, tzinfo=timezone.utc).date(),
            step_days=50,
        )
        self.assertEqual(len(chunks), 2)
        for s_iso, e_iso in chunks:
            d_span = (datetime.fromisoformat(e_iso).date() - datetime.fromisoformat(s_iso).date()).days + 1
            self.assertLessEqual(d_span, 50)

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            # 1. Cold start HTTP 429 -> DEGRADED, empty list, no crash
            resp_429 = SimpleNamespace(status_code=429, headers={}, text="rate limited")
            with patch.object(fetch_donki_cme.requests.Session, "get", return_value=resp_429):
                out_cold = fetch_donki_cme.fetch_donki_catalogs(
                    raw_dir=raw, max_retries=2, backoff_sec=0.0, pace_sec=0.0
                )
            self.assertEqual(out_cold["donki_feed_status"], "DEGRADED")
            self.assertEqual(out_cold["cme"], [])

            # 2. Seed warm cache then test warm overwrite merge + 429 fallback + 15m throttle
            anchor = pd.Timestamp("2026-12-03T00:00:00Z")
            cme_old, flr_old = _sample_cme_records(anchor, with_enlil=False)
            cme_updated, _ = _sample_cme_records(anchor, with_enlil=True)

            # Live warm fetch returns updated CME-002 with enlilList
            def _warm_get(self, url, timeout=25):
                if "/CME?" in url:
                    return SimpleNamespace(status_code=200, text=json.dumps([cme_updated[1]]))
                return SimpleNamespace(status_code=200, text=json.dumps(flr_old))

            (raw / fetch_donki_cme.CME_CACHE_NAME).write_text(json.dumps(cme_old), encoding="utf-8")
            (raw / fetch_donki_cme.FLR_CACHE_NAME).write_text(json.dumps(flr_old), encoding="utf-8")

            with patch.object(fetch_donki_cme.requests.Session, "get", new=_warm_get):
                out_warm = fetch_donki_cme.fetch_donki_catalogs(
                    raw_dir=raw, throttle_sec=0.0, now_utc=anchor.to_pydatetime(), pace_sec=0.0
                )
            self.assertEqual(out_warm["donki_feed_status"], "OK")
            self.assertEqual(len(out_warm["cme"]), 3)
            merged_002 = next(r for r in out_warm["cme"] if r["activityID"].endswith("CME-002"))
            self.assertEqual(len(merged_002["cmeAnalyses"][0]["enlilList"]), 1)

            # Throttle prevents HTTP call within 15 minutes
            with patch.object(fetch_donki_cme.requests.Session, "get", side_effect=AssertionError("Should throttle")):
                out_thr = fetch_donki_cme.fetch_donki_catalogs(
                    raw_dir=raw, throttle_sec=900.0, now_utc=anchor.to_pydatetime()
                )
            self.assertTrue(out_thr["throttled"])
            self.assertEqual(out_thr["donki_feed_status"], "CACHED")
            self.assertEqual(len(out_thr["cme"]), 3)

            # Unthrottled HTTP 429 falls back cleanly to warm cache -> CACHED
            with patch.object(fetch_donki_cme.requests.Session, "get", return_value=resp_429):
                out_fb = fetch_donki_cme.fetch_donki_catalogs(
                    raw_dir=raw,
                    throttle_sec=0.0,
                    now_utc=anchor.to_pydatetime(),
                    max_retries=2,
                    backoff_sec=0.0,
                    pace_sec=0.0,
                )
            self.assertEqual(out_fb["donki_feed_status"], "CACHED")
            self.assertEqual(len(out_fb["cme"]), 3)

    def test_api_cme_health_and_publish_bundle_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data" / "processed"
            raw_dir = root / "data" / "raw"
            sdo_dir = raw_dir / "sdo"
            data_dir.mkdir(parents=True)
            raw_dir.mkdir(parents=True)
            sdo_dir.mkdir(parents=True)

            with patch.object(api, "DATA_DIR", data_dir), \
                 patch.object(api, "RAW_DIR", raw_dir), \
                 patch.object(api, "SDO_DIR", sdo_dir):
                # Fallback /api/cme when unpopulated
                empty_cme = api.get_cme_forecast()
                self.assertEqual(empty_cme["model_version"], "cme_v1_2_elevo_dbm_hybrid")
                self.assertEqual(empty_cme["events"], [])
                self.assertIn("impact_roc_auc", empty_cme["holdout_metrics"])

                # /api/health reports CME version & artifact status
                health = api.get_health()
                self.assertEqual(health["model_versions"]["cme"], "v1_2")
                self.assertTrue(health["triad_models_present"]["cme_v1_2"])
                self.assertIn("omni_30d_rows", health["feeds"])

                # Publish + restore CME artifacts via publish_bundle
                sample_details = {
                    "timestamp": "2026-12-03T00:00:00+00:00",
                    "model_version": "cme_v1_2_elevo_dbm_hybrid",
                    "inference_mode": "ml-worker-blend",
                    "donki_feed_status": "OK",
                    "carrington_27d_ready": False,
                    "active_cme_count_7d": 1,
                    "earth_directed_count": 1,
                    "in_transit_count": 1,
                    "max_impact_probability": 0.72,
                    "max_g1_prob_72h": 0.48,
                    "max_g2_prob_72h": 0.25,
                    "max_predicted_kp_72h": 5.8,
                    "max_predicted_g_scale": "G1",
                    "next_arrival_utc": "2026-12-04T10:00:00+00:00",
                    "next_arrival_hours": 34.0,
                    "next_arrival_q10_utc": "2026-12-04T03:00:00+00:00",
                    "next_arrival_q90_utc": "2026-12-04T20:00:00+00:00",
                    "next_arrival_cme_id": "2026-12-02T00:00:00-CME-001",
                    "alert_level": "WARNING",
                    "holdout_metrics": {"impact_roc_auc": 0.9742},
                    "events": [],
                }
                payload_files = {
                    "cme_details.json": base64.b64encode(json.dumps(sample_details).encode("utf-8")).decode("ascii"),
                    "cme_forecast.csv": base64.b64encode(b"cme_id,impact_probability\n2026-12-02T00:00:00-CME-001,0.72\n").decode("ascii"),
                    "live_donki_cme_90d.json": base64.b64encode(b"[]").decode("ascii"),
                    "live_donki_flr_30d.json": base64.b64encode(b"[]").decode("ascii"),
                    "live_omni_30d.csv": base64.b64encode(b"time,flow_speed,proton_density,bt,bz_gse,p_dyn,kp\n").decode("ascii"),
                }
                req = SimpleNamespace(
                    url=SimpleNamespace(path="/api/internal/publish", scheme="https"),
                    method="POST",
                    client=SimpleNamespace(host="198.51.100.10"),
                    headers={"x-api-key": "worker-secret"},
                    json=self._async_val({"files": payload_files}),
                )
                with patch.dict(os.environ, {"PRISM_ENV": "production", "PRISM_SYNC_TOKEN": "worker-secret"}, clear=False):
                    pub_res = _run_coro(api.publish_worker_bundle(req))
                self.assertEqual(pub_res["status"], "published")

                live_cme = api.get_cme_forecast()
                self.assertEqual(live_cme["alert_level"], "WARNING")
                self.assertAlmostEqual(live_cme["max_impact_probability"], 0.72, places=4)

                collected = publish_bundle.collect_bundle_files(base_dir=root)
                self.assertEqual(sorted(collected.keys()), sorted(payload_files.keys()))

                # Restore verification
                restore_dir = Path(tempfile.mkdtemp())
                fake_resp = SimpleNamespace(status_code=200, json=lambda: {"files": collected})
                with patch.dict(os.environ, {"GITHUB_REPOSITORY": "galaxionx/prism-backend"}, clear=False), \
                     patch.object(publish_bundle.requests, "get", return_value=fake_resp):
                    ok = publish_bundle.restore_prior_state_before_run(base_dir=restore_dir)
                self.assertTrue(ok)
                for raw_name in ("live_donki_cme_90d.json", "live_donki_flr_30d.json", "live_omni_30d.csv"):
                    self.assertTrue((restore_dir / "data" / "raw" / raw_name).is_file())

    def test_arrival_window_lifecycle_and_calibrated_posture_gate(self):
        meta = predict_cme_v1.load_cme_meta()

        def _row(
            cme_id: str,
            start_iso: str,
            *,
            imp: float,
            eta_hrs: float = 80.0,
            q10_hrs: float = 64.0,
            q90_hrs: float = 104.0,
            kp: float = 4.2,
            g1: float = 0.18,
            g2: float = 0.06,
        ) -> dict:
            t_start = pd.Timestamp(start_iso)
            return {
                "cme_id": cme_id,
                "start_time": t_start,
                "time21_5": (t_start + pd.Timedelta(hours=6)).isoformat(),
                "speed": 420.0,
                "half_angle": 32.0,
                "lat": 5.0,
                "lon": -4.0,
                "alpha": 6.4,
                "hit_margin": 25.6,
                "cme_type": "S",
                "impact_probability": imp,
                "has_enlil_eta": True,
                "eta_tier1_hrs": eta_hrs + 4.0,
                "eta_tier2_hrs": eta_hrs,
                "eta_used_hrs": eta_hrs,
                "eta_q10_hrs": q10_hrs,
                "eta_q90_hrs": q90_hrs,
                "enlil_eta_hrs": eta_hrs - 2.0,
                "enlil_arrival_utc": (t_start + pd.Timedelta(hours=eta_hrs - 2.0)).isoformat(),
                "enlil_kp_max": kp,
                "enlil_is_gb": False,
                "predicted_peak_kp": kp,
                "peak_kp_q10": max(0.0, kp - 1.5),
                "peak_kp_q90": min(9.0, kp + 1.8),
                "g1_prob_e2e": g1,
                "g2_prob_e2e": g2,
                "in_flight_cnt": 0.0,
                "will_overtake": False,
                "parent_flare_class": None,
            }

        # Launch at 2026-12-17T00:00Z -> ETA=2026-12-20T08:00Z, P90=2026-12-21T08:00Z
        base_df = pd.DataFrame(
            [
                _row(
                    "2026-12-17T00:00:00-CME-001",
                    "2026-12-17T00:00:00+00:00",
                    imp=0.60,
                    eta_hrs=80.0,
                    q10_hrs=64.0,
                    q90_hrs=104.0,
                    kp=4.2,
                    g1=0.18,
                    g2=0.06,
                )
            ]
        )

        # 1. IN TRANSIT (now < eta_utc) — slow G0 glancing arrival stays LOW / "Glancing Window"
        p_in, _ = predict_cme_v1.build_cme_details_payload(
            base_df,
            meta,
            now_utc=pd.Timestamp("2026-12-19T20:00:00Z"),
            inference_mode="ml-worker-blend",
            donki_feed_status="OK",
            carrington_27d_ready=True,
        )
        ev_in = p_in["events"][0]
        self.assertEqual(ev_in["status"], "IN TRANSIT")
        self.assertTrue(ev_in["earth_directed"])
        self.assertTrue(ev_in["in_transit"])
        self.assertFalse(ev_in["arrival_window_open"])
        self.assertEqual(p_in["in_transit_count"], 1)
        self.assertEqual(p_in["arrival_window_open_count"], 0)
        self.assertAlmostEqual(p_in["active_max_impact_probability"], 0.60, places=4)
        self.assertEqual(p_in["alert_level"], "LOW")
        self.assertEqual(p_in["advisory_label"], "Glancing Window")
        self.assertIsNotNone(p_in["next_arrival_utc"])

        # 2. WINDOW OPEN (eta_utc <= now <= eta_p90_utc) — MUST remain active, NOT PASSED!
        p_win, _ = predict_cme_v1.build_cme_details_payload(
            base_df,
            meta,
            now_utc=pd.Timestamp("2026-12-20T14:00:00Z"),
            inference_mode="ml-worker-blend",
            donki_feed_status="OK",
            carrington_27d_ready=True,
        )
        ev_win = p_win["events"][0]
        self.assertEqual(ev_win["status"], "WINDOW OPEN")
        self.assertTrue(ev_win["in_transit"])
        self.assertTrue(ev_win["arrival_window_open"])
        self.assertEqual(p_win["in_transit_count"], 1)
        self.assertEqual(p_win["arrival_window_open_count"], 1)
        self.assertAlmostEqual(p_win["active_max_impact_probability"], 0.60, places=4)
        self.assertEqual(p_win["alert_level"], "LOW")
        self.assertEqual(p_win["advisory_label"], "Glancing Window")
        self.assertIsNotNone(p_win["next_arrival_utc"])

        # 3. PASSED (now > eta_p90_utc) — clears completely from active corridor posture
        p_done, _ = predict_cme_v1.build_cme_details_payload(
            base_df,
            meta,
            now_utc=pd.Timestamp("2026-12-21T09:00:00Z"),
            inference_mode="api-only-numpy",
            donki_feed_status="OK",
            carrington_27d_ready=True,
        )
        ev_done = p_done["events"][0]
        self.assertEqual(ev_done["status"], "PASSED")
        self.assertFalse(ev_done["in_transit"])
        self.assertFalse(ev_done["arrival_window_open"])
        self.assertEqual(p_done["earth_directed_count"], 1)
        self.assertEqual(p_done["in_transit_count"], 0)
        self.assertEqual(p_done["arrival_window_open_count"], 0)
        self.assertEqual(p_done["active_max_impact_probability"], 0.0)
        self.assertEqual(p_done["max_impact_probability"], 0.0)
        self.assertAlmostEqual(p_done["max_impact_probability_7d"], 0.60, places=4)
        self.assertEqual(p_done["max_predicted_kp_72h"], 0.0)
        self.assertEqual(p_done["max_g1_prob_72h"], 0.0)
        self.assertEqual(p_done["max_g2_prob_72h"], 0.0)
        self.assertIsNone(p_done["next_arrival_utc"])
        self.assertEqual(p_done["alert_level"], "LOW")
        self.assertEqual(p_done["advisory_label"], "Corridor Clear")

        # 4. True G1+ Storm Watch vs. Severe Impact posture calibration
        watch_df = pd.DataFrame(
            [_row("2026-12-19T00:00:00-CME-W", "2026-12-19T00:00:00+00:00", imp=0.55, eta_hrs=60.0, kp=5.1, g1=0.31, g2=0.12)]
        )
        p_watch, _ = predict_cme_v1.build_cme_details_payload(
            watch_df,
            meta,
            now_utc=pd.Timestamp("2026-12-20T00:00:00Z"),
            inference_mode="ml-worker-blend",
            donki_feed_status="OK",
            carrington_27d_ready=True,
        )
        self.assertEqual(p_watch["alert_level"], "WATCH")
        self.assertEqual(p_watch["advisory_label"], "Storm Watch")

        sev_df = pd.DataFrame(
            [_row("2026-12-19T00:00:00-CME-S", "2026-12-19T00:00:00+00:00", imp=0.82, eta_hrs=40.0, kp=7.2, g1=0.80, g2=0.54)]
        )
        p_sev, _ = predict_cme_v1.build_cme_details_payload(
            sev_df,
            meta,
            now_utc=pd.Timestamp("2026-12-20T00:00:00Z"),
            inference_mode="ml-worker-blend",
            donki_feed_status="OK",
            carrington_27d_ready=True,
        )
        self.assertEqual(p_sev["alert_level"], "SEVERE")
        self.assertEqual(p_sev["advisory_label"], "Severe Impact")

    @staticmethod
    def _async_val(val):
        async def _fn():
            return val

        return _fn


if __name__ == "__main__":
    unittest.main(verbosity=2)
