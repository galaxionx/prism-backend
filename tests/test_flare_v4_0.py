"""Unit and artifact integration tests for PRISM Flare v4.0.1 (Vision v3 + Tier-1 14x57 + Monotone T2)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipeline import live_ingest_noaa, predict_flare_v4


class TestFlareV40(unittest.TestCase):
    @staticmethod
    def _make_synthetic_physics_rgb() -> np.ndarray:
        rgb = np.zeros((256, 256, 3), dtype=np.uint8)
        # Bright active region in East hemisphere (col < 127) and secondary region in West hemisphere
        rgb[110:145, 70:105, 0] = 220  # EUV
        rgb[115:140, 75:100, 1] = 200  # HMI |Bz| >= 0.25 gate
        rgb[118:135, 78:95, 2] = 230   # PIL shear proxy
        rgb[90:115, 165:190, 0] = 175
        rgb[95:110, 170:185, 1] = 140
        rgb[98:106, 173:182, 2] = 150
        return rgb

    @staticmethod
    def _make_xrs_and_srs(anchor: pd.Timestamp):
        hrs = pd.date_range(end=anchor, periods=240, freq="1h", tz="UTC")
        xrs_df = pd.DataFrame(
            {
                "time": hrs,
                "n_min": 60,
                "xrsb_p10": -6.3,
                "xrsb_med": -6.0,
                "xrsb_max": -5.3,
                "xrsb_std": 0.12,
                "xrsa_med": -7.1,
                "xrsa_max": -6.3,
                "hard_med": -1.1,
                "hard_p90": -0.7,
            }
        )
        flares_df = pd.DataFrame(
            [
                {
                    "beginTime": (anchor - pd.Timedelta(hours=4)).isoformat(),
                    "classType": "M2.5",
                    "cls": "M",
                    "mag": 2.5,
                    "is_x": 0,
                    "score": 2.398,
                },
                {
                    "beginTime": (anchor - pd.Timedelta(hours=18)).isoformat(),
                    "classType": "C6.0",
                    "cls": "C",
                    "mag": 6.0,
                    "is_x": 0,
                    "score": 1.778,
                },
            ]
        )
        srs_df = pd.DataFrame(
            [
                {
                    "date": (anchor - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                    "srs_n_regions": 4,
                    "srs_total_area": 820,
                    "srs_max_area": 490,
                    "srs_total_spots": 32,
                    "srs_max_mcintosh": 4,
                    "srs_n_beta_gamma": 1,
                    "srs_n_delta": 1,
                    "srs_n_bgd": 1,
                    "srs_max_mag_rank": 5,
                    "srs_ew_area_asym": -0.35,
                }
            ]
        )
        return xrs_df, flares_df, srs_df

    def test_live_xrs_and_srs_parsers_zero_scaling_and_bgd_rank(self):
        t0 = pd.Timestamp("2026-11-20T12:00:00Z")
        xrs_records = [
            {"time_tag": (t0 + pd.Timedelta(minutes=i)).isoformat(), "energy": "0.1-0.8nm", "flux": 2.0e-6}
            for i in range(10)
        ] + [
            {"time_tag": (t0 + pd.Timedelta(minutes=i)).isoformat(), "energy": "0.05-0.4nm", "flux": 2.0e-7}
            for i in range(10)
        ] + [
            {"time_tag": t0.isoformat(), "energy": "0.1-0.8nm", "flux": -99999.0},
            {"time_tag": t0.isoformat(), "energy": "other-band", "flux": 1e-3},
        ]
        hourly = live_ingest_noaa.parse_xrays_to_hourly(xrs_records)
        self.assertEqual(len(hourly), 1)
        # Zero 0.7x/1.34x legacy scaling: exact log10(2e-6) = -5.69897
        self.assertAlmostEqual(float(hourly["xrsb_med"].iloc[0]), float(np.log10(2.0e-6)), places=4)
        self.assertAlmostEqual(float(hourly["hard_med"].iloc[0]), -1.0, places=4)

        srs_records = [
            {
                "observed_date": "2026-11-20",
                "region": 4200,
                "area": 450,
                "number_spots": 22,
                "location": "S15W32",
                "mcintosh": "EKC",
                "mag_type": "Beta-Gamma-Delta",
            },
            {
                "observed_date": "2026-11-20",
                "region": 4201,
                "area": 150,
                "number_spots": 6,
                "location": "N12E20",
                "mcintosh": "CSO",
                "mag_type": "Beta",
            },
        ]
        srs = live_ingest_noaa.parse_srs_records(srs_records)
        self.assertEqual(len(srs), 1)
        self.assertEqual(int(srs["srs_n_bgd"].iloc[0]), 1)
        self.assertEqual(int(srs["srs_max_mag_rank"].iloc[0]), 5)
        self.assertLess(float(srs["srs_ew_area_asym"].iloc[0]), 0.0)  # West-heavy

    def test_vision_v3_ar_crops_and_flux_gated_scalars(self):
        rgb = self._make_synthetic_physics_rgb()
        crops, peak_vals, peak_xs = predict_flare_v4.extract_top_k_ar_crops(rgb, k=3, crop_size=64)
        self.assertEqual(crops.shape, (3, 64, 64, 3))
        self.assertEqual(len(peak_vals), 3)
        self.assertEqual(len(peak_xs), 3)

        feats = predict_flare_v4.compute_v3_image_features(rgb, peak_vals, peak_xs)
        self.assertEqual(len(feats), 19)
        self.assertTrue(0.0 <= feats["pil_clean_p995"] <= 1.0)
        self.assertTrue(0.0 <= feats["pil_core_area"] <= 1.0)
        self.assertGreater(feats["ar1_score"], feats["ar2_score"])

    def test_real_v4_0_1_worker_sdo_outage_and_api_only_modes(self):
        import tensorflow as tf
        from PIL import Image

        meta = predict_flare_v4.load_v4_meta()
        t1_order = meta["tier1_contract"]["feature_order"]
        self.assertEqual(len(t1_order), 57)

        anchor = pd.Timestamp("2026-11-20T12:00:00Z")
        xrs_df, flares_df, srs_df = self._make_xrs_and_srs(anchor)
        raw_seq, scaled_seq, _ = predict_flare_v4.build_t1_sequence_14x57(
            anchor, xrs_df=xrs_df, flares_df=flares_df, srs_df=srs_df, t1_contract=meta["tier1_contract"]
        )
        self.assertEqual(raw_seq.shape, (14, 57))
        self.assertEqual(scaled_seq.shape, (14, 57))
        self.assertTrue(np.isfinite(scaled_seq).all())

        worker = predict_flare_v4.load_v4_worker_models()
        rgb = self._make_synthetic_physics_rgb()
        rgb_224 = np.asarray(Image.fromarray(rgb).resize((224, 224), Image.BILINEAR), dtype=np.uint8)
        crops, peak_vals, peak_xs = predict_flare_v4.extract_top_k_ar_crops(rgb, k=3, crop_size=64)
        sdo_feats = predict_flare_v4.compute_v3_image_features(rgb, peak_vals, peak_xs)
        # Vision v3 expects float32 in [0, 255]
        raw_logits = worker["vision_v3"](
            (
                tf.convert_to_tensor(rgb_224[None, ...], dtype=tf.float32),
                tf.convert_to_tensor(crops[None, ...], dtype=tf.float32),
            ),
            training=False,
        ).numpy()
        self.assertEqual(raw_logits.shape, (1, 2))
        self.assertTrue(np.isfinite(raw_logits).all())
        sdo_feats["vision_mx_logit"] = float(raw_logits[0, 0])
        sdo_feats["vision_x_logit"] = float(raw_logits[0, 1])

        # 1) Full Worker Mode
        row_full, details_full = predict_flare_v4.evaluate_flare_v4(
            anchor, meta, xrs_df, flares_df, srs_df, sdo_feats=sdo_feats, worker_models=worker
        )
        # 2) Worker Mode with SDO outage (Sz = 0 graceful fallback)
        row_nosdo, _ = predict_flare_v4.evaluate_flare_v4(
            anchor, meta, xrs_df, flares_df, srs_df, sdo_feats=None, worker_models=worker
        )
        # 3) Render API-only Pure-NumPy Mode
        row_api, _ = predict_flare_v4.evaluate_flare_v4(
            anchor, meta, xrs_df, flares_df, srs_df, sdo_feats=sdo_feats, worker_models=None
        )

        for row in (row_full, row_nosdo, row_api):
            self.assertTrue(0.0 <= row["flare_probability"] <= 1.0)
            self.assertTrue(0.0 <= row["x_prob_24h"] <= 1.0)
            self.assertIn("v4.0", str(row["model_version"]))
            self.assertTrue(row["srs_max_mag_class"])

        self.assertEqual(row_full["inference_mode"], "ml-worker-v4")
        self.assertEqual(row_api["inference_mode"], "api-only-numpy")
        self.assertIn("recent_events", details_full)
        self.assertEqual(len(details_full["recent_events"]), 1)  # M2.5 within 7d


if __name__ == "__main__":
    unittest.main(verbosity=2)
