"""Phase 1 Backend Regression & Pipeline Verification Tests."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipeline import (
    alert_escalation,
    alert_event_logic,
    alert_fusion,
    alert_lead_category,
    build_features,
    live_ingest_noaa,
    live_ingest_sdo,
    predict_flare_cnn,
    predict_kp_tcn,
    predict_storm_alerts,
)
import api
import run_live_pipeline


class TestBuildFeatures(unittest.TestCase):
    def test_preserves_real_bz_gse_and_falls_back_to_gsm(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_csv = tmp_dir / "raw.csv"
            out_csv = tmp_dir / "out.csv"

            times = pd.date_range("2026-11-25 00:00:00+00:00", periods=4, freq="1h")
            df = pd.DataFrame({
                "time": times,
                "speed": [400.0, np.nan, 420.0, 500.0],
                "density": [5.0, 5.0, 6.0, 10.0],
                "bt": [5.0, 6.0, 7.0, 8.0],
                "bz_gse": [-2.5, np.nan, -4.0, 1.5],
                "bz_gsm": [-3.1, -6.2, -5.0, 1.0],
                "by_gsm": [1.0, 2.0, 3.0, 4.0],
            })
            df.to_csv(raw_csv, index=False)

            out = build_features.build_features(raw_path=raw_csv, out_path=out_csv)

            self.assertEqual(list(out.columns), build_features.FINAL_COLS)
            self.assertAlmostEqual(out.loc[0, "bz_gse"], -2.5, places=4)
            # Row 1 had NaN bz_gse -> filled from bz_gsm (-6.2)
            self.assertAlmostEqual(out.loc[1, "bz_gse"], -6.2, places=4)
            # Row 1 speed was 1h gap -> interpolated between 400 and 420 -> 410
            self.assertAlmostEqual(out.loc[1, "flow_speed"], 410.0, places=4)
            # Row 3 p_dyn = 1.6726e-6 * 10 * 500^2 = 4.1815
            self.assertAlmostEqual(out.loc[3, "p_dyn"], 1.6726e-6 * 10.0 * 250000.0, places=5)

    def test_prefers_active_spacecraft_and_filters_imap_ace_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_csv = tmp_dir / "sw.csv"
            out_csv = tmp_dir / "omni.csv"

            # Same hour contains active SOLAR1 row alongside noisy inactive IMAP/ACE rows
            df = pd.DataFrame({
                "time": [
                    "2026-11-26 15:00:00+00:00",
                    "2026-11-26 15:00:02+00:00",
                    "2026-11-26 15:01:00+00:00",
                ],
                "active_plasma": [True, False, False],
                "speed": [315.0, np.nan, 340.0],
                "density": [1.25, np.nan, 9.2],
                "active_mag": [True, False, False],
                "bt": [4.1, 5.1, 5.8],
                "bz_gse": [0.65, -2.5, -3.5],
                "bz_gsm": [-0.1, -3.0, -4.0],
                "by_gsm": [2.8, 1.0, 0.5],
            })
            df.to_csv(raw_csv, index=False)

            out = build_features.build_features(raw_path=raw_csv, out_path=out_csv)
            self.assertAlmostEqual(out.loc[0, "flow_speed"], 315.0, places=4)
            self.assertAlmostEqual(out.loc[0, "proton_density"], 1.25, places=4)
            self.assertAlmostEqual(out.loc[0, "bz_gse"], 0.65, places=4)

        # Verify ingest deduplication prefers active=True & overall_quality==0
        plasma = pd.DataFrame({
            "time": pd.to_datetime(["2026-11-26 15:00:00+00:00", "2026-11-26 15:00:00+00:00"]),
            "source": ["IMAP", "SOLAR1"],
            "active": [False, True],
            "overall_quality": [1, 0],
            "density": [9.2, 1.25],
        })
        selected = live_ingest_noaa.select_primary_stream(plasma, "overall_quality")
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected.iloc[0]["source"], "SOLAR1")
        self.assertAlmostEqual(float(selected.iloc[0]["density"]), 1.25, places=4)

    def test_ace_1h_historical_backfill_fills_missing_hours_and_skips_when_sufficient(self):
        rtsw_times = pd.date_range("2026-11-26 11:00:00+00:00", periods=24, freq="1h")
        rtsw_df = pd.DataFrame({
            "time": rtsw_times,
            "active_plasma": True,
            "active_mag": True,
            "speed": 310.0,
            "density": 2.0,
            "bt": 6.0,
            "bz_gse": -1.5,
            "by_gsm": 1.0,
        })

        ace_times = pd.date_range("2026-11-20 11:00:00+00:00", periods=168, freq="1h")
        ace_df = pd.DataFrame({
            "time": ace_times,
            "active_plasma": False,
            "active_mag": False,
            "speed": 420.0,
            "density": 5.0,
            "bt": 9.0,
            "bz_gse": -3.0,
            "by_gsm": 2.0,
        })

        with patch.object(live_ingest_noaa, "fetch_ace_1h_backfill", return_value=ace_df) as mock_ace:
            merged = live_ingest_noaa.merge_with_historical_backfill(rtsw_df)
            mock_ace.assert_called_once()
            self.assertGreaterEqual(len(merged["time"].dt.floor("1h").unique()), 168)
            # Overlapping RTSW hour must retain RTSW active telemetry rather than ACE 1h
            latest_row = merged[merged["time"] == rtsw_times[0]].iloc[0]
            self.assertAlmostEqual(float(latest_row["speed"]), 310.0, places=4)
            self.assertTrue(bool(latest_row["active_plasma"]))

        # When rolling buffer already covers >= 72 hours, skip extra ACE archive fetch
        with patch.object(live_ingest_noaa, "fetch_ace_1h_backfill") as mock_ace_skip:
            skipped = live_ingest_noaa.merge_with_historical_backfill(merged)
            mock_ace_skip.assert_not_called()
            self.assertEqual(len(skipped), len(merged))


class TestTCNSlidingWindow(unittest.TestCase):
    def test_tcn_models_and_sliding_window_parity(self):
        features_path = BASE_DIR / "data" / "processed" / "omni_features_live.csv"
        if not features_path.exists():
            self.skipTest("omni_features_live.csv not present")

        live_df = pd.read_csv(features_path)
        artifacts = predict_kp_tcn.load_artifacts()

        self.assertEqual(artifacts["model_3h"].input_shape, (None, 24, 6))
        self.assertEqual(artifacts["model_6h"].input_shape, (None, 24, 6))
        self.assertEqual(artifacts["scaler"].n_features_in_, 6)

        df_3h, df_6h = predict_kp_tcn.predict_sliding_windows(live_df, artifacts, max_windows=32)
        expected_rows = min(len(live_df) - 23, 32)
        self.assertEqual(len(df_3h), expected_rows)
        self.assertEqual(len(df_6h), expected_rows)
        self.assertGreater(len(df_3h), 1)
        self.assertTrue(((df_3h["kp_pred"] >= 0.0) & (df_3h["kp_pred"] <= 9.0)).all())
        self.assertTrue(((df_6h["kp_pred"] >= 0.0) & (df_6h["kp_pred"] <= 9.0)).all())

        # Exact single-tail parity check on the latest window
        tail_df = predict_kp_tcn.prepare_tcn_features(live_df.tail(24))
        tail_scaled = artifacts["scaler"].transform(tail_df[predict_kp_tcn.FEATURE_COLS])
        tail_seq = tail_scaled.reshape((1, 24, 6)).astype(np.float32)
        single_3h = float(np.clip(artifacts["model_3h"].predict(tail_seq, verbose=0)[0][0], 0.0, 9.0))
        single_6h = float(np.clip(artifacts["model_6h"].predict(tail_seq, verbose=0)[0][0], 0.0, 9.0))

        self.assertAlmostEqual(float(df_3h["kp_pred"].iloc[-1]), single_3h, places=5)
        self.assertAlmostEqual(float(df_6h["kp_pred"].iloc[-1]), single_6h, places=5)


class TestAlertPersistenceAndFusion(unittest.TestCase):
    def test_persistence_filters_single_spike_and_keeps_sustained_storm_during_cooldown(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_dir = tmp_dir / "data" / "processed"
            data_dir.mkdir(parents=True, exist_ok=True)
            times = pd.date_range("2026-11-26 00:00:00+00:00", periods=6, freq="1h")

            # Hour 0: LOW, Hour 1: 1h WATCH spike (should be suppressed), Hours 2..5: sustained WARNING
            kp_3h = pd.DataFrame({"time": times, "kp_pred": [2.0, 4.3, 2.2, 5.5, 5.8, 5.4]})
            kp_6h = pd.DataFrame({"time": times, "kp_pred": [2.0, 2.5, 2.8, 5.2, 5.6, 5.1]})
            kp_3h.to_csv(data_dir / "kp_predictions_lead3h.csv", index=False)
            kp_6h.to_csv(data_dir / "kp_predictions_lead6h.csv", index=False)

            with patch.object(predict_storm_alerts, "BASE_DIR", tmp_dir), \
                 patch.object(alert_event_logic, "DATA_DIR", data_dir), \
                 patch.object(alert_lead_category, "DATA_DIR", data_dir), \
                 patch.object(alert_escalation, "DATA_DIR", data_dir), \
                 patch.object(alert_fusion, "FILE_3H", data_dir / "kp_storm_alerts_operational_3h.csv"), \
                 patch.object(alert_fusion, "FILE_6H", data_dir / "kp_storm_alerts_operational_6h.csv"), \
                 patch.object(alert_fusion, "OUT_FILE", data_dir / "kp_storm_alerts_fused.csv"):

                predict_storm_alerts.generate_alerts()
                alert_event_logic.main()
                alert_lead_category.main()
                alert_escalation.main()
                alert_fusion.main()

                fused = pd.read_csv(data_dir / "kp_storm_alerts_fused.csv")
                # Hour 1 single spike suppressed to LOW; Hour 3 only 1st WARNING row so still LOW;
                # Hours 4 and 5 reach persistence >= 2 and stay WARNING even during 6h cooldown!
                self.assertEqual(fused.loc[1, "storm_alert_fused"], "LOW")
                self.assertEqual(fused.loc[4, "storm_alert_fused"], "WARNING")
                self.assertEqual(fused.loc[5, "storm_alert_fused"], "WARNING")

    def test_sdo_ingest_rejects_corrupt_bytes_and_preserves_prior_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdo_dir = Path(tmp)
            target = sdo_dir / "latest_aia_193.jpg"
            target.write_bytes(b"valid-prior-cache")

            class FakeResp:
                content = b"<html>502 Bad Gateway</html>"

                def raise_for_status(self):
                    return None

            with patch.object(live_ingest_sdo, "SDO_DIR", sdo_dir), \
                 patch.object(live_ingest_sdo.requests, "get", return_value=FakeResp()):
                ok = live_ingest_sdo.download_sdo_image("aia_193", "https://example.invalid/img.jpg", retries=2, delay=0.0)

            self.assertFalse(ok)
            self.assertEqual(target.read_bytes(), b"valid-prior-cache")
            self.assertFalse((sdo_dir / "latest_aia_193.jpg.tmp").exists())

    def test_fusion_handles_empty_6h_dataframe(self):
        df3 = pd.DataFrame({
            "time": pd.to_datetime(["2026-11-26 10:00:00+00:00"]),
            "storm_alert_operational_3h": ["NONE"],
            "storm_event_alert_3h": ["WATCH"],
            "alert_lead_category_3h": ["SHORT-TERM"],
        })
        df6 = pd.DataFrame(columns=["time", "alert_level_6h", "lead_category_6h"])
        out = alert_fusion.fuse_alerts(df3, df6)
        self.assertEqual(len(out), 1)
        self.assertEqual(out.loc[0, "storm_alert_fused"], "WATCH")


class TestFlareEngineAndAPI(unittest.TestCase):
    def test_physics_rgb_and_offline_flare_inference(self):
        aia_path = BASE_DIR / "data" / "raw" / "sdo" / "latest_aia_193.jpg"
        hmi_path = BASE_DIR / "data" / "raw" / "sdo" / "latest_hmi_mag.jpg"
        if not aia_path.exists() or not hmi_path.exists():
            self.skipTest("SDO sample images not present")

        rgb = predict_flare_cnn.build_physics_rgb(aia_path, hmi_path)
        self.assertEqual(rgb.shape, (256, 256, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        # Bottom NASA banner rows (>=476 at 512 -> >=238 at 256) must be masked out in AIA channel
        self.assertEqual(int(rgb[245:, :, 0].sum()), 0)

        phys = predict_flare_cnn.extract_physics_features(rgb)
        cnn_model, meta = predict_flare_cnn.load_flare_artifacts()
        self.assertEqual(cnn_model.input_shape, (None, 256, 256, 3))

        tensor = np.expand_dims(rgb.astype(np.float32) / 255.0, axis=0)
        cnn_prob = float(cnn_model.predict(tensor, verbose=0)[0][0])
        self.assertGreaterEqual(cnn_prob, 0.0)
        self.assertLessEqual(cnn_prob, 1.0)

        pers = predict_flare_cnn.extract_persistence_features(
            pd.Timestamp.now(tz="UTC"),
            pd.DataFrame(columns=["beginTime", "classType", "is_x", "score"]),
        )
        feat_map = {"cnn_logit": predict_flare_cnn.prob_to_logit(cnn_prob), **phys, **pers}
        for key in meta["feature_order"]:
            self.assertIn(key, feat_map)
            self.assertTrue(np.isfinite(feat_map[key]))

    def test_in_process_pipeline_offline_and_api_json_safety(self):
        flare_csv = BASE_DIR / "data" / "processed" / "solar_flare_forecast.csv"
        prior_flare = flare_csv.read_text(encoding="utf-8") if flare_csv.exists() else None
        try:
            with patch.object(
                predict_flare_cnn,
                "fetch_live_goes_flares",
                return_value=(pd.DataFrame(columns=["beginTime", "classType", "is_x", "score"]), "OFFLINE_TEST"),
            ):
                run_live_pipeline.run_pipeline(skip_ingest=True)

            # Verify multi-row sliding window output landed in processed CSVs
            kp3 = pd.read_csv(BASE_DIR / "data" / "processed" / "kp_predictions_lead3h.csv")
            fused = pd.read_csv(BASE_DIR / "data" / "processed" / "kp_storm_alerts_fused.csv")
            self.assertGreater(len(kp3), 1)
            self.assertEqual(len(kp3), len(fused))
        finally:
            if prior_flare is not None:
                flare_csv.write_text(prior_flare, encoding="utf-8")

        # Verify FastAPI endpoint handlers return strictly JSON-compliant outputs (no NaN/Inf)
        for endpoint_fn in (
            api.get_status,
            api.get_alerts,
            api.get_telemetry,
            api.get_history,
            api.get_forecast,
            api.get_flare_forecast,
        ):
            payload = endpoint_fn()
            encoded = json.dumps(payload, allow_nan=False)
            self.assertIsInstance(encoded, str)

        self.assertEqual(api.get_status()["status"], "ready")
        self.assertIn("kp_3h", api.get_forecast())
        self.assertIn("kp_6h", api.get_forecast())


if __name__ == "__main__":
    unittest.main(verbosity=2)
