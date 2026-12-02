"""Unit and artifact integration tests for PRISM Kp v2.1 (TCN-BiGRU + LightGBM + Split-Conformal)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipeline import model_loader, predict_kp_v2


class TestKpV21(unittest.TestCase):
    @staticmethod
    def _make_omni(hours: int = 48) -> pd.DataFrame:
        idx = pd.date_range("2026-11-10T00:00:00Z", periods=hours, freq="1h", tz="UTC")
        t = np.arange(hours, dtype=np.float64)
        return pd.DataFrame(
            {
                "time": idx,
                "flow_speed": 420.0 + 40.0 * np.sin(t / 6.0),
                "bz_gse": -2.5 + 3.0 * np.cos(t / 4.0),
                "by_gsm": 1.8 * np.sin(t / 5.0),
                "bt": 6.0 + 1.5 * np.abs(np.sin(t / 7.0)),
                "proton_density": 5.5 + 2.0 * np.cos(t / 8.0),
            }
        )

    def test_feature_contract_and_anti_leakage_kp_exclusion(self):
        scaler_path = model_loader.ensure_artifact("omni_scaler_v2_1.json")
        scaler_cfg = json.loads(scaler_path.read_text(encoding="utf-8"))
        feature_order = scaler_cfg["feature_order"]
        self.assertEqual(len(feature_order), 26)

        omni = self._make_omni(hours=48)
        t_last = pd.Timestamp(omni["time"].iloc[-1])
        kp_obs = pd.DataFrame(
            [
                {"time": (t_last - pd.Timedelta(hours=9)).isoformat(), "kp": 2.33, "observed": "observed"},
                {"time": (t_last - pd.Timedelta(hours=6)).isoformat(), "kp": 3.00, "observed": "estimated"},
                {"time": (t_last - pd.Timedelta(hours=3)).isoformat(), "kp": 8.67, "observed": "predicted"},
                {"time": (t_last + pd.Timedelta(hours=3)).isoformat(), "kp": 9.00, "observed": "observed"},
            ]
        )

        feats = predict_kp_v2.prepare_kp_v2_features(omni, kp_obs_df=kp_obs)
        for col in feature_order:
            self.assertIn(col, feats.columns)
            self.assertTrue(np.isfinite(feats[col].to_numpy()).all(), f"Non-finite values in {col}")

        # Neither predicted Kp=8.67 nor future Kp=9.00 may leak into causal Kp lags
        self.assertLess(float(feats["kp"].max()), 5.0)
        self.assertLess(float(feats["kp_max_24h"].max()), 5.0)

    def test_seq_to_tabular_and_regime_stacker_math(self):
        rng = np.random.default_rng(7)
        x_seq = rng.normal(size=(5, 24, 26)).astype(np.float32)
        x_tab = predict_kp_v2.seq_to_tabular(x_seq)
        self.assertEqual(x_tab.shape, (5, 182))
        self.assertEqual(x_tab.dtype, np.float32)
        np.testing.assert_allclose(x_tab[:, :26], x_seq[:, -1, :])
        np.testing.assert_allclose(x_tab[:, 26:52], x_seq[:, -2, :])
        np.testing.assert_allclose(x_tab[:, 52:78], x_seq[:, -4, :])
        np.testing.assert_allclose(x_tab[:, 78:104], x_seq[:, -7, :])
        np.testing.assert_allclose(x_tab[:, 104:130], x_seq.mean(axis=1), rtol=1e-5)
        np.testing.assert_allclose(x_tab[:, 130:156], x_seq.max(axis=1), rtol=1e-5)
        np.testing.assert_allclose(x_tab[:, 156:182], x_seq.std(axis=1), rtol=1e-5)

        cfg = {
            "w_lgb_low": 0.25,
            "w_lgb_high": 0.70,
            "gate_center": 4.0,
            "gate_slope": 1.2,
            "skew_boost": 0.15,
        }
        quiet = predict_kp_v2.apply_regime_stacker(
            cfg,
            nn_m=np.array([1.5]),
            lgb_m=np.array([1.5]),
            lgb_q90=np.array([2.5]),
        )
        storm = predict_kp_v2.apply_regime_stacker(
            cfg,
            nn_m=np.array([6.0]),
            lgb_m=np.array([7.0]),
            lgb_q90=np.array([8.5]),
        )
        self.assertTrue(0.0 <= quiet[0] <= 9.0)
        self.assertTrue(0.0 <= storm[0] <= 9.0)
        self.assertGreater(storm[0], 6.5)

    def test_real_v2_1_artifacts_inference_and_conformal_ordering(self):
        artifacts = predict_kp_v2.load_v2_artifacts()
        omni = self._make_omni(hours=48)
        t_last = pd.Timestamp(omni["time"].iloc[-1])
        kp_obs = pd.DataFrame(
            [
                {"time": (t_last - pd.Timedelta(hours=h)).isoformat(), "kp": 2.33, "observed": "observed"}
                for h in range(3, 30, 3)
            ]
        )

        df_3h, df_6h = predict_kp_v2.predict_sliding_windows_v2(
            omni, kp_obs, artifacts, max_windows=12
        )
        self.assertEqual(len(df_3h), 12)
        self.assertEqual(len(df_6h), 12)
        for df in (df_3h, df_6h):
            for col in ("time", "kp_pred", "kp_q10", "kp_q90", "kp_neural", "kp_lgbm", "model_version"):
                self.assertIn(col, df.columns)
            self.assertTrue((df["kp_q10"] >= 0.0).all())
            self.assertTrue((df["kp_q10"] <= df["kp_pred"]).all())
            self.assertTrue((df["kp_pred"] <= df["kp_q90"]).all())
            self.assertTrue((df["kp_q90"] <= 9.0).all())
            self.assertIn("v2_1", str(df["model_version"].iloc[-1]))

    def test_sha256_manifest_rejects_tampered_kp_booster(self):
        manifest = BASE_DIR / "models" / "kp_v2_1_checksums.json"
        self.assertTrue(manifest.exists())
        real_booster = BASE_DIR / "models" / "lgbm_kp_forecast_3h_v2_1.txt"
        self.assertTrue(model_loader.verify_artifact_sha256(real_booster, manifest))

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fake = d / "lgbm_kp_forecast_3h_v2_1.txt"
            fake.write_bytes(b"corrupted-lightgbm-model")
            tmp_manifest = d / "kp_v2_1_checksums.json"
            tmp_manifest.write_text(
                json.dumps({"lgbm_kp_forecast_3h_v2_1.txt": hashlib.sha256(b"original-model").hexdigest()}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                model_loader.verify_artifact_sha256(fake, tmp_manifest)

    def test_download_fallback_chain_and_mandatory_sha256(self):
        payload = b"valid-model-payload"
        digest = hashlib.sha256(payload).hexdigest()

        class _FakeResp:
            def __init__(self, json_body=None, chunks=None):
                self._json = json_body
                self._chunks = chunks or []

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                return None

            def json(self):
                return self._json

            def iter_content(self, chunk_size=65536):
                yield from self._chunks

        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            (mdir / "artifact_checksums.json").write_text(
                json.dumps({"sample.txt": digest, "tampered.txt": digest}),
                encoding="utf-8",
            )

            # 1) GITHUB_TOKEN used when GH_PAT unset
            release_meta = _FakeResp(
                json_body={"assets": [{"name": "sample.txt", "url": "https://api.example/asset/1"}]}
            )
            asset_stream = _FakeResp(chunks=[payload])
            mock_get = MagicMock(side_effect=[release_meta, asset_stream])
            with patch.dict(os.environ, {"GITHUB_TOKEN": "ghs_test_token"}, clear=False):
                os.environ.pop("GH_PAT", None)
                os.environ.pop("PRISM_MODEL_BASE_URL", None)
                with patch.object(model_loader.requests, "get", mock_get):
                    resolved = model_loader.ensure_artifact("sample.txt", models_dir=mdir)
            self.assertEqual(resolved.read_bytes(), payload)
            self.assertEqual(
                mock_get.call_args_list[0].kwargs["headers"]["Authorization"],
                "token ghs_test_token",
            )

            # 2) Public release download used when both GH_PAT and GITHUB_TOKEN are unset
            pub_stream = _FakeResp(chunks=[b"corrupt-bytes"])
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GH_PAT", None)
                os.environ.pop("GITHUB_TOKEN", None)
                os.environ.pop("PRISM_MODEL_BASE_URL", None)
                with patch.object(model_loader.requests, "get", return_value=pub_stream) as pub_get:
                    with self.assertRaises(ValueError):
                        model_loader.ensure_artifact("tampered.txt", models_dir=mdir)
            self.assertIn(
                "/releases/download/models-v2/tampered.txt",
                pub_get.call_args.args[0],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
