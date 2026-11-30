"""Unit and artifact integration tests for PRISM SEP v1.2 (Unified Zero-Keras >=10 MeV Forecaster)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipeline import live_ingest_noaa, predict_sep_v1


class TestSepV12(unittest.TestCase):
    @staticmethod
    def _make_inputs(anchor: pd.Timestamp, *, storm: bool = False):
        hrs = pd.date_range(end=anchor, periods=365, freq="1h", tz="UTC")
        p10_vals = np.full(len(hrs), 0.18, dtype=np.float64)
        xrs_med = np.full(len(hrs), -7.0, dtype=np.float64)
        xrs_max = np.full(len(hrs), -6.5, dtype=np.float64)
        sw_speed = np.full(len(hrs), 390.0, dtype=np.float64)
        sw_bt = np.full(len(hrs), 5.0, dtype=np.float64)
        bz_gse = np.full(len(hrs), 0.5, dtype=np.float64)
        srs_lon = 25.0
        flares = []

        if storm:
            p10_vals[-12:] = np.linspace(1.5, 18.0, 12)
            xrs_med[-12:] = -5.1
            xrs_max[-6:] = -3.7  # X-level XRS spike
            sw_speed[-6:] = 780.0
            sw_bt[-6:] = 18.0
            bz_gse[-6:] = -14.0
            srs_lon = 58.0  # Well-connected West Limb (W58 Parker Spiral)
            flares = [
                {
                    "beginTime": (anchor - pd.Timedelta(hours=2)).isoformat(),
                    "classType": "X3.4",
                    "cls": "X",
                    "mag": 3.4,
                    "is_x": 1,
                    "score": 3.531,
                }
            ]

        protons_df = pd.DataFrame({"time": hrs, "p10": p10_vals})
        xrs_df = pd.DataFrame(
            {
                "time": hrs,
                "xrsb_p10": xrs_med - 0.1,
                "xrsb_med": xrs_med,
                "xrsb_max": xrs_max,
                "xrsb_std": 0.15 if storm else 0.03,
                "xrsa_max": xrs_max - 0.6,
                "hard_p90": -0.6 if storm else -0.9,
            }
        )
        omni_df = pd.DataFrame(
            {
                "time": hrs,
                "flow_speed": sw_speed,
                "bt": sw_bt,
                "bz_gse": bz_gse,
                "proton_density": 14.0 if storm else 5.0,
            }
        )
        srs_df = pd.DataFrame(
            [
                {
                    "date": anchor.strftime("%Y-%m-%d"),
                    "srs_n_regions": 4 if storm else 1,
                    "srs_total_area": 950 if storm else 40,
                    "srs_max_area": 620 if storm else 40,
                    "srs_max_mcintosh": 5 if storm else 1,
                    "srs_n_delta": 2 if storm else 0,
                    "srs_n_bgd": 1 if storm else 0,
                    "srs_ew_area_asym": -0.90 if storm else 0.70,
                }
            ]
        )
        flares_df = pd.DataFrame(flares)
        return protons_df, xrs_df, omni_df, srs_df, flares_df, srs_lon

    def test_protons_parser_filters_strictly_10mev(self):
        t0 = "2026-11-20T10:15:00Z"
        recs = [
            {"time_tag": t0, "energy": ">=10 MeV", "flux": 12.5},
            {"time_tag": "2026-11-20T10:45:00Z", "energy": ">=10 MeV", "flux": 17.5},
            {"time_tag": t0, "energy": ">=50 MeV", "flux": 2.0},
            {"time_tag": t0, "energy": ">=100 MeV", "flux": 0.4},
            {"time_tag": t0, "energy": ">=10 MeV", "flux": -1.0},
        ]
        df = live_ingest_noaa.parse_protons_records(recs)
        self.assertEqual(len(df), 1)
        self.assertAlmostEqual(float(df["p10"].iloc[0]), 15.0, places=4)

    def test_52_feature_contract_unclamped_floor_and_west_limb_drivers(self):
        meta = predict_sep_v1.load_sep_meta()
        order = meta["feature_order"]
        self.assertEqual(len(order), 52)

        anchor = pd.Timestamp("2026-11-20T12:00:00Z")
        # Sparse 1-row proton input should still preserve cold-start stability & 0.05 floor (not 0.65 clamp)
        sparse_p = pd.DataFrame({"time": [anchor - pd.Timedelta(hours=1)], "p10": [0.05]})
        vec_sparse, summary_sparse = predict_sep_v1.build_sep_v12_features(
            anchor, sparse_p, None, None, None, None, order
        )
        self.assertEqual(vec_sparse.shape, (1, 52))
        self.assertTrue(np.isfinite(vec_sparse).all())
        idx_log_now = order.index("log_p10_now")
        self.assertAlmostEqual(float(vec_sparse[0, idx_log_now]), float(np.log10(0.05)), places=4)
        self.assertAlmostEqual(float(summary_sparse["p10_excess_14d"]), 0.0, places=4)

        q_inputs = self._make_inputs(anchor, storm=False)
        s_inputs = self._make_inputs(anchor, storm=True)
        vec_q, sum_q = predict_sep_v1.build_sep_v12_features(anchor, *q_inputs[:5], order)
        vec_s, sum_s = predict_sep_v1.build_sep_v12_features(anchor, *s_inputs[:5], order)
        self.assertGreater(sum_s["parker_west_conn"], sum_q["parker_west_conn"])
        self.assertGreater(float(vec_s[0, order.index("west_x_x_24h")]), 0.0)

    def test_real_lgbm_blend_and_pure_numpy_scoring_and_scale_rules(self):
        meta = predict_sep_v1.load_sep_meta()
        boosters = predict_sep_v1.load_sep_lgbm()
        order = meta["feature_order"]
        anchor = pd.Timestamp("2026-11-20T12:00:00Z")

        for storm_flag in (False, True):
            inputs = self._make_inputs(anchor, storm=storm_flag)
            x_raw, summary = predict_sep_v1.build_sep_v12_features(anchor, *inputs[:5], order)
            res_blend = predict_sep_v1.score_sep_v12(x_raw, meta, summary, anchor, boosters=boosters)
            res_numpy = predict_sep_v1.score_sep_v12(x_raw, meta, summary, anchor, boosters=None)

            self.assertEqual(res_blend["inference_mode"], "ml-worker-blend")
            self.assertEqual(res_numpy["inference_mode"], "api-only-numpy")
            for res in (res_blend, res_numpy):
                self.assertTrue(0.0 <= res["s1_prob_6h"] <= 1.0)
                self.assertTrue(0.0 <= res["s1_prob_24h"] <= 1.0)
                self.assertTrue(0.05 <= res["predicted_peak_pfu_24h"] <= 100000.0)
                self.assertIn(res["predicted_s_scale_24h"], {"S0", "S1", "S2", "S3", "S4", "S5"})
                self.assertTrue(json.dumps(res, allow_nan=False))

        self.assertEqual(predict_sep_v1.flux_to_s_scale(9.9), "S0")
        self.assertEqual(predict_sep_v1.flux_to_s_scale(10.0), "S1")
        self.assertEqual(predict_sep_v1.flux_to_s_scale(100.0), "S2")
        self.assertEqual(predict_sep_v1.flux_to_s_scale(1000.0), "S3")
        self.assertEqual(predict_sep_v1.flux_to_s_scale(10000.0), "S4")
        self.assertEqual(predict_sep_v1.flux_to_s_scale(100000.0), "S5")

        self.assertEqual(predict_sep_v1.classify_sep_alert(0.02, 0.05, 0.2), "LOW")
        self.assertEqual(predict_sep_v1.classify_sep_alert(0.05, 0.15, 0.5), "WATCH")
        self.assertEqual(predict_sep_v1.classify_sep_alert(0.20, 0.40, 2.0), "WARNING")
        self.assertEqual(predict_sep_v1.classify_sep_alert(0.75, 0.80, 15.0), "SEVERE")


if __name__ == "__main__":
    unittest.main(verbosity=2)
