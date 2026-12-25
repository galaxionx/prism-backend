"""Phase 2 Backend API Enrichment & Observability Tests."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import api
import run_live_pipeline
from pipeline import predict_flare_cnn


class TestPhase2Endpoints(unittest.TestCase):
    def test_health_endpoint_schema_and_models(self):
        health = api.get_health()
        encoded = json.dumps(health, allow_nan=False)
        self.assertIsInstance(encoded, str)
        self.assertEqual(health["version"], "2.0.0")
        self.assertIn("models_present", health)
        self.assertTrue(health["models_present"]["tcn_3h"])
        self.assertTrue(health["models_present"]["tcn_6h"])
        self.assertTrue(health["models_present"]["sdo_cnn_v2"])
        self.assertIn("feeds", health)
        self.assertIn("sync_state", health)

    def test_kp_comparison_endpoint_returns_series_and_handles_missing_files(self):
        comp = api.get_kp_comparison()
        json.dumps(comp, allow_nan=False)
        self.assertIn("prism_3h", comp)
        self.assertIn("prism_6h", comp)
        self.assertIn("noaa_kp", comp)
        self.assertIn("fused_alerts", comp)
        if comp["prism_3h"]:
            self.assertIn("time_iso", comp["prism_3h"][0])
            self.assertIn("kp_pred", comp["prism_3h"][0])

        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp)
            with patch.object(api, "DATA_DIR", empty_dir), patch.object(api, "RAW_DIR", empty_dir):
                empty_comp = api.get_kp_comparison()
                self.assertEqual(empty_comp, {
                    "prism_3h": [],
                    "prism_6h": [],
                    "noaa_kp": [],
                    "fused_alerts": [],
                })

    def test_kp_comparison_excludes_far_future_predicted_bins(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            raw = Path(tmp) / "raw"
            raw.mkdir()

            pd.DataFrame({
                "time": ["2026-11-26 12:00:00+00:00", "2026-11-26 15:00:00+00:00"],
                "kp_pred": [0.7, 0.8],
            }).to_csv(d / "kp_predictions_lead3h.csv", index=False)
            pd.DataFrame({
                "time": ["2026-11-26 12:00:00+00:00", "2026-11-26 15:00:00+00:00"],
                "kp_pred": [0.9, 1.0],
            }).to_csv(d / "kp_predictions_lead6h.csv", index=False)
            pd.DataFrame({
                "time_tag": [
                    "2026-11-26T09:00:00",
                    "2026-11-26T12:00:00",
                    "2026-11-26T15:00:00",
                    "2026-11-26T21:00:00",
                    "2026-11-27T03:00:00",
                ],
                "kp": [1.0, 1.33, 2.0, 3.0, 5.0],
                "observed": ["observed", "observed", "estimated", "estimated", "predicted"],
            }).to_csv(raw / "live_kp_observed.csv", index=False)

            with patch.object(api, "DATA_DIR", d), patch.object(api, "RAW_DIR", raw):
                comp = api.get_kp_comparison()

            returned_times = [row["time_iso"] for row in comp["noaa_kp"]]
            self.assertEqual(len(returned_times), 3)
            self.assertNotIn("2026-11-27 03:00:00+00:00", returned_times)
            self.assertNotIn("2026-11-26 09:00:00+00:00", returned_times)

            # Unstarted future bins labeled "estimated" by NOAA forecast JSON must become "predicted"
            now_h = pd.Timestamp.now(tz="UTC").floor("1h")
            pd.DataFrame({
                "time": [(now_h - pd.Timedelta(hours=3)).isoformat(), now_h.isoformat()],
                "kp_pred": [0.7, 0.8],
            }).to_csv(d / "kp_predictions_lead3h.csv", index=False)
            pd.DataFrame({
                "time": [(now_h - pd.Timedelta(hours=3)).isoformat(), now_h.isoformat()],
                "kp_pred": [0.9, 1.0],
            }).to_csv(d / "kp_predictions_lead6h.csv", index=False)
            pd.DataFrame({
                "time_tag": [
                    (now_h - pd.Timedelta(hours=3)).isoformat(),
                    (now_h + pd.Timedelta(hours=3)).isoformat(),
                ],
                "kp": [1.0, 5.0],
                "observed": ["observed", "estimated"],
            }).to_csv(raw / "live_kp_observed.csv", index=False)
            with patch.object(api, "DATA_DIR", d), patch.object(api, "RAW_DIR", raw):
                future_comp = api.get_kp_comparison()
            self.assertEqual(future_comp["noaa_kp"][0]["observed"], "observed")
            self.assertEqual(future_comp["noaa_kp"][1]["observed"], "predicted")

    def test_nan_and_empty_csv_resilience_across_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            pd.DataFrame(columns=["time", "kp_pred"]).to_csv(d / "kp_predictions_lead3h.csv", index=False)
            pd.DataFrame(columns=["time", "kp_pred"]).to_csv(d / "kp_predictions_lead6h.csv", index=False)
            pd.DataFrame({"time": ["2026-11-26T00:00:00Z"], "flow_speed": [float("nan")], "bz_gse": [-2.0], "p_dyn": [1.0], "bt": [5.0]}).to_csv(d / "omni_features_live.csv", index=False)
            pd.DataFrame(columns=["timestamp", "flare_probability", "risk_level"]).to_csv(d / "solar_flare_forecast.csv", index=False)

            with patch.object(api, "DATA_DIR", d), patch.object(api, "RAW_DIR", d):
                for fn in (api.get_alerts, api.get_telemetry, api.get_history, api.get_forecast, api.get_flare_forecast):
                    res = fn()
                    json.dumps(res, allow_nan=False)
                self.assertIsNone(api.get_telemetry()["telemetry"]["flow_speed"])
                self.assertEqual(api.get_forecast(), {"kp_3h": 0.0, "kp_6h": 0.0})

    def test_flare_details_generation_and_recent_events(self):
        aia_path = BASE_DIR / "data" / "raw" / "sdo" / "latest_aia_193.jpg"
        hmi_path = BASE_DIR / "data" / "raw" / "sdo" / "latest_hmi_mag.jpg"
        if not aia_path.exists() or not hmi_path.exists():
            self.skipTest("SDO sample images not present")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_csv = tmp_dir / "solar_flare_forecast.csv"
            details_json = tmp_dir / "solar_flare_details.json"
            phys_png = tmp_dir / "latest_physics_rgb.png"

            now = pd.Timestamp.now(tz="UTC")
            mock_goes = pd.DataFrame([
                {"beginTime": now - pd.Timedelta(hours=10), "classType": "M2.4", "is_x": 0, "score": 1.38},
                {"beginTime": now - pd.Timedelta(hours=2), "classType": "X1.1", "is_x": 1, "score": 2.04},
            ])

            with patch.object(predict_flare_cnn, "OUTPUT_FILE", out_csv), \
                 patch.object(predict_flare_cnn, "DETAILS_FILE", details_json), \
                 patch.object(predict_flare_cnn, "PHYSICS_RGB_PATH", phys_png), \
                 patch.object(predict_flare_cnn, "fetch_live_goes_flares", return_value=(mock_goes, "OK")):
                predict_flare_cnn.main()

            self.assertTrue(details_json.exists())
            with patch.object(api, "DATA_DIR", tmp_dir):
                details = api.get_flare_details()

            json.dumps(details, allow_nan=False)
            self.assertEqual(len(details["recent_events"]), 2)
            self.assertEqual(details["recent_events"][0]["class_type"], "X1.1")
            self.assertIn("euv_p99", details["physics"])
            self.assertIn("cnn_logit", details["contributions"])
            self.assertIn("roc_auc", details["holdout_metrics"])

    def test_progress_callback_and_sse_stream_generator(self):
        events = []
        with patch.object(
            predict_flare_cnn,
            "fetch_live_goes_flares",
            return_value=(pd.DataFrame(columns=["beginTime", "classType", "is_x", "score"]), "OFFLINE_TEST"),
        ):
            flare_csv = BASE_DIR / "data" / "processed" / "solar_flare_forecast.csv"
            details_json = BASE_DIR / "data" / "processed" / "solar_flare_details.json"
            prior_csv = flare_csv.read_text(encoding="utf-8") if flare_csv.exists() else None
            prior_json = details_json.read_text(encoding="utf-8") if details_json.exists() else None
            try:
                run_live_pipeline.run_pipeline(
                    skip_ingest=True,
                    progress_callback=lambda step, total, name, status: events.append((step, total, name, status)),
                )
            finally:
                if prior_csv is not None:
                    flare_csv.write_text(prior_csv, encoding="utf-8")
                if prior_json is not None:
                    details_json.write_text(prior_json, encoding="utf-8")

        expected_steps = len(
            [
                step
                for step in run_live_pipeline._load_full_steps()
                if step[0]
                not in (
                    "pipeline.live_ingest_noaa",
                    "pipeline.fetch_gfz_hp60",
                    "pipeline.live_ingest_sdo",
                    "pipeline.fetch_donki_cme",
                )
            ]
        )
        self.assertEqual(expected_steps, 10)
        self.assertEqual(len(events), expected_steps * 2)  # 10 offline steps x (running + completed)
        self.assertEqual(events[0][0], 1)
        self.assertEqual(events[-1][3], "completed")

        # Drive async SSE endpoint & iterator synchronously (no loopback socketpair needed)
        def _step_coro(coro):
            try:
                coro.send(None)
            except StopIteration as stop:
                return stop.value
            raise AssertionError("Expected synchronous coroutine completion without awaiting I/O")

        resp = _step_coro(api.stream_sync_progress())
        first_chunk = _step_coro(resp.body_iterator.__anext__())
        self.assertTrue(str(first_chunk).startswith("data: "))
        parsed = json.loads(str(first_chunk).removeprefix("data: ").strip())
        self.assertIn("status", parsed)
        self.assertFalse(parsed["running"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
