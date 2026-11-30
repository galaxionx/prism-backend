"""Phase 5 Split-Worker API & Zero-TensorFlow Render Runtime Tests."""

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException
import pandas as pd
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import api
from pipeline import predict_flare_cnn
from scripts import publish_bundle


def _run_coro(coro):
    """Steps a single-await coroutine to completion without Proactor socketpair()."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


def _png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(255, 140, 20)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fake_json_request(
    *,
    client_host: str = "198.51.100.10",
    headers: dict[str, str] | None = None,
    body: dict | None = None,
):
    hdrs = {k.lower(): v for k, v in (headers or {}).items()}

    async def _json():
        return body

    return SimpleNamespace(
        url=SimpleNamespace(path="/api/internal/publish", scheme="https"),
        method="POST",
        client=SimpleNamespace(host=client_host),
        headers=hdrs,
        json=_json,
    )


class TestSplitWorkerArchitecture(unittest.TestCase):
    def setUp(self):
        with api._rate_lock:
            api._rate_buckets.clear()
        with api._sync_lock:
            api._is_syncing = False
            api._last_sync_started_epoch = 0.0

    def test_api_only_runtime_never_imports_tensorflow_or_sklearn(self):
        code = (
            "import sys; "
            "import api, run_live_pipeline; "
            "from pipeline import live_ingest_noaa, build_features, live_ingest_sdo, "
            "predict_flare_cnn, predict_kp_v2, predict_flare_v4, predict_sep_v1; "
            "assert 'tensorflow' not in sys.modules, 'tensorflow imported!'; "
            "assert 'sklearn' not in sys.modules, 'sklearn imported!'; "
            "assert 'lightgbm' not in sys.modules, 'lightgbm imported!'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

        req_lines = [
            line.split("#", 1)[0].strip().lower()
            for line in (BASE_DIR / "requirements-api.txt").read_text(encoding="utf-8").splitlines()
            if line.split("#", 1)[0].strip()
        ]
        req_pkgs = "\n".join(req_lines)
        for banned in ("tensorflow", "lightgbm", "scikit-learn", "sklearn", "torch", "catboost"):
            self.assertNotIn(banned, req_pkgs, f"Heavy ML package {banned} leaked into requirements-api.txt")

    def test_fast_ingest_v4_and_sep_run_without_heavy_ml_imports(self):
        import textwrap

        code = textwrap.dedent(
            """
            import sys
            import tempfile
            from pathlib import Path
            from unittest.mock import patch
            import pandas as pd
            from pipeline import predict_flare_v4, predict_sep_v1

            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                raw = d / "raw"
                proc = d / "proc"
                raw.mkdir()
                proc.mkdir()
                idx = pd.date_range("2026-11-01", periods=240, freq="1h", tz="UTC")
                pd.DataFrame(
                    {
                        "time": idx,
                        "n_min": 60,
                        "xrsb_p10": -6.8,
                        "xrsb_med": -6.5,
                        "xrsb_max": -6.1,
                        "xrsb_std": 0.08,
                        "xrsa_med": -7.6,
                        "xrsa_max": -7.2,
                        "hard_med": -1.1,
                        "hard_p90": -0.8,
                    }
                ).to_csv(raw / "live_xrs_hourly_14d.csv", index=False)
                pd.DataFrame(
                    [
                        {
                            "beginTime": idx[-2].isoformat(),
                            "classType": "C2.1",
                            "cls": "C",
                            "mag": 2.1,
                            "is_x": 0,
                            "score": 1.322,
                        }
                    ]
                ).to_csv(raw / "live_flares_30d.csv", index=False)
                pd.DataFrame(
                    [
                        {
                            "date": idx[-1].strftime("%Y-%m-%d"),
                            "srs_n_regions": 2,
                            "srs_total_area": 240,
                            "srs_max_area": 180,
                            "srs_total_spots": 12,
                            "srs_max_mcintosh": 3,
                            "srs_n_beta_gamma": 1,
                            "srs_n_delta": 0,
                            "srs_n_bgd": 0,
                            "srs_max_mag_rank": 3,
                            "srs_ew_area_asym": -0.25,
                        }
                    ]
                ).to_csv(raw / "live_srs_30d.csv", index=False)
                pd.DataFrame({"time": idx, "p10": 0.5, "p10_max": 0.8}).to_csv(
                    raw / "live_protons_15d.csv", index=False
                )
                pd.DataFrame(
                    {
                        "time": idx,
                        "flow_speed": 420.0,
                        "bz_gse": -2.0,
                        "by_gsm": 1.0,
                        "bt": 6.0,
                        "proton_density": 5.0,
                    }
                ).to_csv(proc / "omni_features_live.csv", index=False)

                predict_flare_v4.refresh_goes_calibration_from_cache(data_dir=proc, raw_dir=raw)
                predict_sep_v1.refresh_sep_fast_ingest(data_dir=proc, raw_dir=raw)

                assert (proc / "solar_flare_forecast.csv").exists(), "solar_flare_forecast.csv missing"
                assert (proc / "solar_flare_details.json").exists(), "solar_flare_details.json missing"
                assert (proc / "sep_forecast.csv").exists(), "sep_forecast.csv missing"
                assert (proc / "sep_details.json").exists(), "sep_details.json missing"
                assert "tensorflow" not in sys.modules, "tensorflow imported!"
                assert "lightgbm" not in sys.modules, "lightgbm imported!"
                assert "sklearn" not in sys.modules, "sklearn imported!"
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_publish_endpoint_auth_validation_and_delivery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data" / "processed"
            raw_dir = root / "data" / "raw"
            sdo_dir = raw_dir / "sdo"

            with patch.object(api, "DATA_DIR", data_dir), \
                 patch.object(api, "RAW_DIR", raw_dir), \
                 patch.object(api, "SDO_DIR", sdo_dir):

                # 1. Fail closed when PRISM_SYNC_TOKEN is unset (even in dev)
                with patch.dict(os.environ, {"PRISM_ENV": "development", "PRISM_SYNC_TOKEN": ""}, clear=False):
                    with self.assertRaises(HTTPException) as ctx:
                        _run_coro(api.publish_worker_bundle(_fake_json_request(body={"files": {}})))
                    self.assertEqual(ctx.exception.status_code, 403)

                # 2. Reject invalid token & path traversal / disallowed filenames
                with patch.dict(os.environ, {"PRISM_ENV": "production", "PRISM_SYNC_TOKEN": "worker-secret"}, clear=False):
                    with self.assertRaises(HTTPException) as ctx:
                        _run_coro(
                            api.publish_worker_bundle(
                                _fake_json_request(headers={"X-API-Key": "wrong"}, body={"files": {}})
                            )
                        )
                    self.assertEqual(ctx.exception.status_code, 401)

                    with self.assertRaises(HTTPException) as ctx:
                        _run_coro(
                            api.publish_worker_bundle(
                                _fake_json_request(
                                    headers={"X-API-Key": "worker-secret"},
                                    body={"files": {"../api.py": base64.b64encode(b"hack").decode("ascii")}},
                                )
                            )
                        )
                    self.assertEqual(ctx.exception.status_code, 400)

                    # 3. Reject corrupted PNG payload
                    with self.assertRaises(HTTPException) as ctx:
                        _run_coro(
                            api.publish_worker_bundle(
                                _fake_json_request(
                                    headers={"X-API-Key": "worker-secret"},
                                    body={"files": {"latest_physics_rgb.png": base64.b64encode(b"not-a-png").decode("ascii")}},
                                )
                            )
                        )
                    self.assertEqual(ctx.exception.status_code, 400)

                    # 4. Valid bundle publishes atomically and turns /api/health green in api-only mode
                    files_payload = {
                        "kp_predictions_lead3h.csv": base64.b64encode(
                            b"time,kp_pred\n2026-11-26T20:00:00+00:00,2.3\n"
                        ).decode("ascii"),
                        "kp_predictions_lead6h.csv": base64.b64encode(
                            b"time,kp_pred\n2026-11-26T20:00:00+00:00,2.7\n"
                        ).decode("ascii"),
                        "solar_flare_details.json": base64.b64encode(
                            json.dumps({"flare_probability": 0.18, "risk_level": "QUIET"}).encode("utf-8")
                        ).decode("ascii"),
                        "latest_physics_rgb.png": _png_b64(),
                    }
                    res = _run_coro(
                        api.publish_worker_bundle(
                            _fake_json_request(
                                headers={"X-API-Key": "worker-secret"},
                                body={"files": files_payload},
                            )
                        )
                    )
                    self.assertEqual(res["status"], "published")
                    self.assertEqual(sorted(res["files_written"]), sorted(files_payload.keys()))

                    with patch.dict(os.environ, {"PRISM_API_ONLY": "true"}, clear=False):
                        health = api.get_health()
                        self.assertEqual(health["status"], "ok")
                        self.assertEqual(health["runtime_mode"], "api-only")

                    collected = publish_bundle.collect_bundle_files(base_dir=root)
                    self.assertEqual(sorted(collected.keys()), sorted(files_payload.keys()))

    def test_restore_prior_solarwind_buffer_preserves_7day_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_bytes = b"time,speed,density,bt,bz_gse\n2026-11-25T00:00:00+00:00,400,5,6,-1\n"
            fake_payload = {"files": {"live_solarwind.csv": base64.b64encode(csv_bytes).decode("ascii")}}
            fake_resp = SimpleNamespace(status_code=200, json=lambda: fake_payload)

            with patch.dict(os.environ, {"GITHUB_REPOSITORY": "galaxionx/prism-backend"}, clear=False), \
                 patch.object(publish_bundle.requests, "get", return_value=fake_resp) as mock_get:
                restored = publish_bundle.restore_prior_state_before_run(base_dir=root)
                self.assertTrue(restored)
                mock_get.assert_called_once()
                self.assertEqual((root / "data" / "raw" / "live_solarwind.csv").read_bytes(), csv_bytes)

    def test_fast_ingest_and_cached_goes_calibration_work_without_tensorflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_csv = root / "solar_flare_forecast.csv"
            details_json = root / "solar_flare_details.json"

            cached_details = {
                "timestamp": "2026-11-26T18:00:00+00:00",
                "cnn_vision_probability": 0.2,
                "physics": {
                    "euv_p99": 0.72,
                    "euv_p995": 0.78,
                    "euv_bright_area": 0.02,
                    "bz_sum_log": 9.8,
                    "bz_p995": 0.65,
                    "bz_strong_area": 0.01,
                    "pil_sum_log": 7.5,
                    "pil_max": 0.85,
                    "pil_p998": 0.45,
                    "pil_strong_area": 0.005,
                },
            }
            details_json.write_text(json.dumps(cached_details), encoding="utf-8")

            now = pd.Timestamp.now(tz="UTC")
            flares = pd.DataFrame({
                "beginTime": [now - pd.Timedelta(hours=2)],
                "classType": ["M5.0"],
                "is_x": [0],
                "score": [1.7],
            })

            with patch.object(predict_flare_cnn, "OUTPUT_FILE", out_csv), \
                 patch.object(predict_flare_cnn, "DETAILS_FILE", details_json), \
                 patch.object(predict_flare_cnn, "fetch_live_goes_flares", return_value=(flares, "OK")):
                ok = predict_flare_cnn.refresh_goes_calibration_from_cache()
                self.assertTrue(ok)
                self.assertTrue(out_csv.exists())
                df = pd.read_csv(out_csv)
                self.assertEqual(int(df["mx_flares_24h"].iloc[0]), 1)

        with patch.dict(os.environ, {"PRISM_ENV": "development", "PRISM_SYNC_TOKEN": "", "PRISM_SYNC_COOLDOWN_SEC": "60"}, clear=False):
            with patch.object(api.threading, "Thread") as fake_thread:
                req = _fake_json_request(client_host="127.0.0.1")
                res = api.trigger_fast_ingest(req)
                self.assertEqual(res, {"status": "started", "mode": "fast-ingest"})
                fake_thread.return_value.start.assert_called_once()

    def test_api_only_sync_reports_missing_and_dispatched_ml_worker_status(self):
        with patch.dict(
            os.environ,
            {
                "PRISM_ENV": "development",
                "PRISM_API_ONLY": "true",
                "PRISM_SYNC_TOKEN": "",
                "PRISM_GH_REPO": "",
                "PRISM_GH_DISPATCH_TOKEN": "",
            },
            clear=False,
        ):
            self.assertFalse(api.get_health()["ml_worker_configured"])
            with patch.object(api.threading, "Thread"):
                res = api.trigger_sync(_fake_json_request(client_host="127.0.0.1"))
            self.assertEqual(res["status"], "started")
            self.assertEqual(res["mode"], "api-only")
            self.assertEqual(res["ml_worker_status"], "missing_config")
            self.assertEqual(api.get_health()["sync_state"]["ml_worker_status"], "missing_config")

        with api._sync_lock:
            api._is_syncing = False
            api._last_sync_started_epoch = 0.0

        with patch.dict(
            os.environ,
            {
                "PRISM_ENV": "development",
                "PRISM_API_ONLY": "true",
                "PRISM_SYNC_TOKEN": "",
                "PRISM_GH_REPO": "galaxionx/prism-backend",
                "PRISM_GH_DISPATCH_TOKEN": "github_pat_test",
            },
            clear=False,
        ):
            self.assertTrue(api.get_health()["ml_worker_configured"])
            fake_resp = SimpleNamespace(status_code=204, text="")
            with patch.object(api.requests, "post", return_value=fake_resp) as mock_post, \
                 patch.object(api.threading, "Thread", side_effect=lambda target, **kw: SimpleNamespace(start=target)):
                with patch.object(api, "_run_pipeline_bg"):
                    res = api.trigger_sync(_fake_json_request(client_host="127.0.0.1"))
            self.assertEqual(res["status"], "started")
            self.assertEqual(res["ml_worker_status"], "dispatching")
            mock_post.assert_called_once()
            self.assertEqual(api.get_health()["sync_state"]["ml_worker_status"], "dispatched")


if __name__ == "__main__":
    unittest.main(verbosity=2)
