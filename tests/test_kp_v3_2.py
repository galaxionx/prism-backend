"""Unit, causality, zero-ML-import, and API-contract tests for PRISM Kp v3.2."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import api
from pipeline import fetch_gfz_hp60, model_loader, predict_kp_v3_2
from scripts import publish_bundle


def _make_synthetic_grid(hours: int = 72, end_iso: str = "2026-12-25T18:00:00Z") -> pd.DataFrame:
    end_ts = pd.Timestamp(end_iso)
    idx = pd.date_range(end=end_ts, periods=hours, freq="1h", tz="UTC")
    t = np.arange(hours, dtype=np.float64)
    return pd.DataFrame(
        {
            "flow_speed": 430.0 + 60.0 * np.sin(t / 7.0),
            "bz_gsm": -3.0 + 4.0 * np.cos(t / 5.0),
            "by_gsm": 2.5 * np.sin(t / 6.0),
            "bt": 7.5 + 2.5 * np.abs(np.sin(t / 8.0)),
            "proton_density": 6.0 + 2.0 * np.cos(t / 9.0),
            "hp60": np.clip(2.0 + 1.5 * np.sin(t / 6.0), 0.0, 9.0),
            "kp": np.clip(2.0 + 1.2 * np.sin((t - 1.0) / 6.0), 0.0, 9.0),
        },
        index=idx,
    )


def _make_sample_cme(start_iso: str, speed: float = 1350.0, half_angle: float = 52.0) -> pd.DataFrame:
    st = pd.Timestamp(start_iso)
    t21 = st + pd.Timedelta(hours=3)
    return pd.DataFrame(
        [
            {
                "cme_id": f"TEST-{st.strftime('%Y%m%d%H')}",
                "start_ts": st,
                "time21_5": t21,
                "avail_ts": max(st, t21),
                "speed": speed,
                "half_angle": half_angle,
                "lat": 2.0,
                "lon": -4.0,
                "alpha_deg": 4.47,
                "hit_margin": half_angle - 4.47,
            }
        ]
    )


class TestKpV32(unittest.TestCase):
    def test_all_16_artifacts_verified_and_additive_checksum_manifest(self):
        mdir = BASE_DIR / "models"
        art = json.loads((mdir / "artifact_checksums.json").read_text(encoding="utf-8"))
        sub = json.loads((mdir / "kp_v3_2_checksums.json").read_text(encoding="utf-8"))

        self.assertEqual(len(art), 47)
        self.assertEqual(len(sub), 16)
        self.assertEqual(len(model_loader.KP_V3_2_RELEASE_ASSETS), 15)

        # Ensure prior engines stayed intact for instant rollback
        for prior_key in (
            "omni_scaler_v2_1.json",
            "tcn_kp_forecast_3h_v2_1.keras",
            "sdo_flare_meta_v4_0.json",
            "sep_meta_v1_2.json",
            "cme_meta_v1_2.json",
        ):
            self.assertIn(prior_key, art)

        for fname, digest in sub.items():
            self.assertEqual(art.get(fname), digest)
            p = mdir / fname
            self.assertTrue(p.is_file(), f"Missing {p}")
            self.assertTrue(model_loader.verify_artifact_sha256(p, mdir / "artifact_checksums.json"))
            self.assertTrue(model_loader.verify_artifact_sha256(p, mdir / "kp_v3_2_checksums.json"))

        # Enforce LF endings on tracked metadata JSON
        self.assertNotIn(b"\r", (mdir / "kp_v3_2_meta.json").read_bytes())
        self.assertNotIn(b"\r", (mdir / "artifact_checksums.json").read_bytes())

    def test_api_only_zero_heavy_ml_imports_in_fresh_subprocess(self):
        code = textwrap.dedent(
            """
            import sys
            import tempfile
            from pathlib import Path
            import numpy as np
            import pandas as pd

            import api
            import run_live_pipeline
            from pipeline import fetch_gfz_hp60, predict_kp_v3_2

            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                raw = root / "raw"
                proc = root / "proc"
                raw.mkdir()
                proc.mkdir()
                idx = pd.date_range("2026-12-20T00:00:00Z", periods=60, freq="1h", tz="UTC")
                pd.DataFrame({
                    "time": idx.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "flow_speed": 450.0,
                    "proton_density": 6.0,
                    "bt": 8.0,
                    "bz_gse": -3.0,
                    "p_dyn": 2.0,
                }).to_csv(proc / "omni_features_live.csv", index=False)
                pd.DataFrame({
                    "time": idx.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "hp60": 2.33,
                }).to_csv(raw / "live_hp60_60d.csv", index=False)
                summary = predict_kp_v3_2.refresh_kp_fast_ingest(data_dir=proc, raw_dir=raw, force_ridge=True)
                assert summary is not None
                assert summary["inference_mode"] == "api-only-numpy"

            for banned in ("tensorflow", "keras", "lightgbm", "sklearn", "scipy"):
                assert banned not in sys.modules, f"{banned} imported in api-only-numpy path!"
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

    def test_tabular_200_shape_causality_and_cme_gate_invariance(self):
        meta = predict_kp_v3_2.load_v3_2_meta()
        self.assertEqual(len(meta["l1_feature_order"]), 52)
        self.assertEqual(len(meta["cme_feature_order"]), 8)

        # Gate strictly zero at or below floor (0.30) and zero when cov == 0
        raw_cme = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.30, 0.5, 1.0, 5.0, 1.0, 1.0, 0.5, 0.4], [0.75, 0.8, 2.0, 6.0, 2.0, 1.2, 0.8, 0.7]])
        x_sc, gate = predict_kp_v3_2.scale_cme_features_zero_preserving(raw_cme, np.array([1.0, 1.0, 1.0]), meta)
        self.assertEqual(float(gate[0, 0]), 0.0)
        self.assertEqual(float(gate[1, 0]), 0.0)
        self.assertAlmostEqual(float(gate[2, 0]), 1.0, places=5)
        _, gate_nocov = predict_kp_v3_2.scale_cme_features_zero_preserving(raw_cme, np.array([0.0, 0.0, 0.0]), meta)
        self.assertEqual(float(gate_nocov.max()), 0.0)

        # 200-column tabular shape check
        x_seq = np.zeros((4, 24, 52), dtype=np.float32)
        x_tab = predict_kp_v3_2.extract_compact_tabular(x_seq, np.zeros((4, 8), dtype=np.float32), meta)
        self.assertEqual(x_tab.shape, (4, 200))

        # Causality: poisoning future rows & adding a future CME must yield 0.0 diff on past rows
        base = _make_synthetic_grid(hours=96)
        cut = 70
        t_cut = base.index[cut]
        poisoned = base.copy()
        poisoned.iloc[cut + 1 :] = 9999.0
        cme_clean = _make_sample_cme(str(base.index[10]))
        cme_future = pd.concat([cme_clean, _make_sample_cme(str(t_cut + pd.Timedelta(hours=1)), speed=2500.0)], ignore_index=True)

        for h in (1, 3, 6):
            fc = predict_kp_v3_2.build_kp_v3_2_l1_features(base, h, meta).iloc[: cut + 1]
            fp = predict_kp_v3_2.build_kp_v3_2_l1_features(poisoned, h, meta).iloc[: cut + 1]
            self.assertEqual(float(np.nanmax(np.abs((fc - fp).to_numpy()))), 0.0)
            cc = predict_kp_v3_2.compute_cme_corridor_features(base.index, cme_clean, base, meta, h).iloc[: cut + 1]
            cp = predict_kp_v3_2.compute_cme_corridor_features(base.index, cme_future, base, meta, h).iloc[: cut + 1]
            self.assertEqual(float(np.max(np.abs((cc - cp).to_numpy()))), 0.0)

        # Verify actual Keras models obey exact zero CME output invariance when cme_gate == 0
        artifacts = predict_kp_v3_2.load_v3_2_artifacts()
        zeros_g = np.zeros((4, 1), dtype=np.float32)
        for h in (1, 3, 6):
            hk = f"{h}h"
            nn = artifacts["models"][hk]["nn"]
            n_th = int(meta["horizons"][hk]["n_thresh"])
            out_a = predict_kp_v3_2._extract_ord_logits(
                nn.predict({"seq_input": x_seq, "cme_input": np.zeros((4, 8), dtype=np.float32), "cme_gate": zeros_g}, verbose=0),
                n_th,
            )
            out_b = predict_kp_v3_2._extract_ord_logits(
                nn.predict({"seq_input": x_seq, "cme_input": np.ones((4, 8), dtype=np.float32), "cme_gate": zeros_g}, verbose=0),
                n_th,
            )
            self.assertEqual(float(np.max(np.abs(out_a - out_b))), 0.0)

    def test_dual_mode_monotonic_quantiles_tails_and_ridge_formula(self):
        artifacts = predict_kp_v3_2.load_v3_2_artifacts()
        meta = artifacts["meta"]
        base = _make_synthetic_grid(hours=72)
        cme = _make_sample_cme(str(base.index[-40]), speed=1400.0, half_angle=55.0)

        ml_res = predict_kp_v3_2.predict_sliding_windows_v3_2(base, cme, meta, models=artifacts["models"], max_windows=12)
        np_res = predict_kp_v3_2.predict_sliding_windows_v3_2(base, cme, meta, models=None, max_windows=12)

        for label, res in (("ml-worker-blend", ml_res), ("api-only-numpy", np_res)):
            for h in (1, 3, 6):
                df = res[h]
                self.assertEqual(len(df), 12)
                self.assertEqual(df["inference_mode"].iloc[-1], label)
                self.assertTrue((df["kp_q10"] <= df["kp_pred"]).all(), f"{label} {h}h p10 > pred")
                self.assertTrue((df["kp_pred"] <= df["kp_q75"]).all(), f"{label} {h}h pred > p75")
                self.assertTrue((df["kp_q75"] <= df["kp_q90"]).all(), f"{label} {h}h p75 > p90")
                self.assertTrue((df["g1_prob"] <= 1.0).all())
                self.assertTrue((df["g1_prob"] >= df["g2_prob"]).all())
                self.assertTrue((df["g2_prob"] >= df["g3_prob"]).all())
                self.assertTrue((df["g3_prob"] >= 0.0).all())

        # Verify Ridge conformal half-width floor: max(0.60, conformal_q_pad + 0.55)
        for h in (1, 3, 6):
            pad = float(meta["horizons"][f"{h}h"]["regime_stacker"]["conformal_q_pad"])
            expected_half = max(0.60, pad + 0.55)
            row = np_res[h].iloc[-1]
            if 1.0 <= float(row["kp_pred"]) <= 7.5:
                self.assertAlmostEqual(float(row["kp_q90"] - row["kp_pred"]), expected_half, delta=0.01)

    def test_peak_6h_aggregation_and_fresh_worker_preservation(self):
        dfs = {
            1: pd.DataFrame([{"kp_pred": 3.40, "g1_prob": 0.12, "g2_prob": 0.03, "g3_prob": 0.01}]),
            3: pd.DataFrame([{"kp_pred": 5.32, "g1_prob": 0.68, "g2_prob": 0.24, "g3_prob": 0.05}]),
            6: pd.DataFrame([{"kp_pred": 5.32, "g1_prob": 0.55, "g2_prob": 0.18, "g3_prob": 0.02}]),
        }
        pk = predict_kp_v3_2.compute_peak_6h_summary(dfs)
        self.assertEqual(pk["peak_kp_next_6h"], 5.32)
        self.assertEqual(pk["peak_horizon_hours"], 3)  # earliest horizon wins exact tie
        self.assertEqual(pk["peak_window_hours"], 6)
        self.assertEqual(pk["peak_window_label"], "Next 6h")
        self.assertEqual(pk["peak_g_scale"], "G1")
        self.assertAlmostEqual(pk["max_g1_prob_6h"], 0.68, places=4)
        self.assertAlmostEqual(pk["max_g2_prob_6h"], 0.24, places=4)
        self.assertAlmostEqual(pk["max_g3_prob_6h"], 0.05, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            raw = Path(tmp) / "raw"
            proc.mkdir()
            raw.mkdir()
            fresh = {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "inference_mode": "ml-worker-blend",
                "peak_kp_next_6h": 4.2,
            }
            (proc / "kp_v3_2_summary.json").write_text(json.dumps(fresh), encoding="utf-8")
            kept = predict_kp_v3_2.refresh_kp_fast_ingest(data_dir=proc, raw_dir=raw)
            self.assertEqual(kept["inference_mode"], "ml-worker-blend")
            self.assertEqual(kept["peak_kp_next_6h"], 4.2)

    def test_gfz_hp60_negative_masking_outage_fallback_and_kp_lag3h_fallback(self):
        parsed = fetch_gfz_hp60.parse_gfz_hp60_json(
            {
                "datetime": ["2026-12-25T10:00:00Z", "2026-12-25T11:00:00Z", "2026-12-25T12:00:00Z"],
                "Hp60": [2.33, -1.0, 3.67],
            }
        )
        self.assertEqual(len(parsed), 3)
        self.assertTrue(pd.isna(parsed["hp60"].iloc[1]))
        self.assertAlmostEqual(float(parsed["hp60"].iloc[2]), 3.67, places=2)

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            cache = raw / "live_hp60_60d.csv"
            parsed.to_csv(cache, index=False)
            with (
                patch.object(fetch_gfz_hp60.requests, "get", side_effect=RuntimeError("GFZ timeout")),
                patch.object(fetch_gfz_hp60, "_fetch_gfz_nowcast_ftp", side_effect=RuntimeError("FTP timeout")),
            ):
                res = fetch_gfz_hp60.fetch_gfz_hp60(raw_dir=raw, max_retries=1, backoff_sec=0.0)
            self.assertEqual(res["status"], "CACHED")
            self.assertEqual(res["rows"], 3)

        # Feature engineering must fall back cleanly to confirmed kp_lag3h when hp60 is absent
        meta = predict_kp_v3_2.load_v3_2_meta()
        no_hp = _make_synthetic_grid(hours=40).drop(columns=["hp60"])
        feats = predict_kp_v3_2.build_kp_v3_2_l1_features(no_hp, 3, meta)
        self.assertTrue(np.isfinite(feats["hp60_lag1h"].iloc[-1]))
        self.assertAlmostEqual(float(feats["hp60_lag1h"].iloc[-1]), float(feats["kp_lag3h"].iloc[-1]), places=5)

    def test_api_contracts_and_worker_asset_manifests(self):
        self.assertIn("live_hp60_60d.csv", publish_bundle.RESTORE_RAW_FILES)
        self.assertIn("live_hp60_60d.csv", api.RAW_PUBLISH_FILES)
        self.assertIn("kp_predictions_lead1h.csv", api.PROCESSED_PUBLISH_FILES)
        self.assertIn("kp_v3_2_summary.json", api.PROCESSED_PUBLISH_FILES)

        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            raw = Path(tmp) / "raw"
            proc.mkdir()
            raw.mkdir()
            base = _make_synthetic_grid(hours=48)
            base[["hp60"]].reset_index().rename(columns={"index": "time"}).to_csv(raw / "live_hp60_60d.csv", index=False)
            pd.DataFrame(
                [{"time": str(base.index[-1]), "flow_speed": 460.0, "bz_gse": -2.5, "p_dyn": 2.1, "bt": 7.5}]
            ).to_csv(proc / "omni_features_live.csv", index=False)
            pd.DataFrame(
                [{"time_tag": base.index[-4].isoformat(), "kp": 2.67, "observed": "observed"}]
            ).to_csv(raw / "live_kp_observed.csv", index=False)

            meta = predict_kp_v3_2.load_v3_2_meta()
            np_res = predict_kp_v3_2.predict_sliding_windows_v3_2(base, None, meta, models=None, max_windows=12)
            predict_kp_v3_2._write_v3_2_outputs(
                np_res, meta, data_dir=proc, inference_mode="api-only-numpy", hp60_feed_status="OK"
            )

            with patch.object(api, "DATA_DIR", proc), patch.object(api, "RAW_DIR", raw):
                health = api.get_health()
                status = api.get_status()
                fc = api.get_forecast()
                comp = api.get_kp_comparison()
                alerts = api.get_alerts()
                tel = api.get_telemetry()

            self.assertEqual(health["model_versions"]["kp"], "v3_2")
            self.assertTrue(health["triad_models_present"]["kp_v3_2"])
            self.assertIn("hp60_60d_rows", health["feeds"])
            self.assertEqual(status["model_versions"]["kp"], "v3_2")

            for key in (
                "kp_1h", "kp_3h", "kp_6h",
                "kp_1h_q75", "kp_3h_q75", "kp_6h_q75",
                "kp_1h_g1_prob", "kp_3h_g2_prob", "kp_6h_g3_prob",
                "peak_kp_next_6h", "peak_horizon_hours", "peak_window_hours",
                "peak_window_label", "peak_g_scale",
                "max_g1_prob_6h", "max_g2_prob_6h", "max_g3_prob_6h",
                "inference_mode",
            ):
                self.assertIn(key, fc, f"Missing {key} in /api/forecast")
            json.dumps(fc, allow_nan=False)

            self.assertIn("prism_1h", comp)
            self.assertIn("prism_3h", comp)
            self.assertIn("prism_6h", comp)
            self.assertIn("kp_q75", comp["prism_3h"][-1])
            self.assertIn("g1_prob", comp["prism_3h"][-1])
            self.assertIn("peak_kp_next_6h", comp)
            self.assertIn("kp_alert", alerts)
            self.assertIn("hp60_latest", tel)


if __name__ == "__main__":
    unittest.main(verbosity=2)
