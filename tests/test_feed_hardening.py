"""Unit tests for IPv4-pinned GFZ Hp60 and NASA SDO live ingestion hardening."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
from PIL import Image
import urllib3.util.connection as urllib3_cn

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipeline import fetch_gfz_hp60, http_ipv4, live_ingest_sdo

SAMPLE_NOWCAST_TXT = "\n".join(
    [
        "# PURPOSE: GFZ Hpo nowcast",
        "# YYYY MM DD hh.h hh.m days days_m Hp60 ap60 D",
        "",
        "2026 12 25 22.0 22.50 34692.91667 34692.93750  2.333  10 0",
        "2026 12 25 23.0 23.50 34692.95833 34692.97917  3.000  15 0",
        "2026 12 25 24.0 24.50 34693.00000 34693.02083  1.667   6 0",
        "2026 12 26 01.0 01.50 34693.04167 34693.06250 -1.000  -1 0",
        "bad line with too few cols",
        "2026 12 26 02.0 02.50 34693.08333 34693.10417  4.333  32 0",
    ]
)

SAMPLE_ALL_MISSING_TXT = "\n".join(
    [
        "# Header only + sentinel",
        "2026 12 26 20.0 20.50 34693.83333 34693.85417 -1.000 -1 0",
        "2026 12 26 21.0 21.50 34693.87500 34693.89583 -1.000 -1 0",
    ]
)


def _mock_response(status_code: int = 200, *, text: str = "", json_data=None, content: bytes = b"") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.content = content or text.encode("utf-8")
    if json_data is not None:
        resp.json.return_value = json_data
    return resp


def _make_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(220, 140, 40)).save(buf, format="JPEG")
    return buf.getvalue()


def _make_warm_cache(end_dt: datetime, days: int = 58) -> pd.DataFrame:
    idx = pd.date_range(end=end_dt, periods=days * 24, freq="1h", tz="UTC")
    return pd.DataFrame({"time": idx.strftime("%Y-%m-%dT%H:%M:%SZ"), "hp60": 2.0})


class TestFeedHardening(unittest.TestCase):
    def test_parse_gfz_nowcast_txt_masks_negatives_and_rolls_hour_24(self):
        parsed = fetch_gfz_hp60.parse_gfz_hp60_nowcast_txt(SAMPLE_NOWCAST_TXT)
        self.assertEqual(list(parsed.columns), ["time", "hp60"])
        self.assertEqual(len(parsed), 5)
        self.assertEqual(parsed["time"].iloc[0], "2026-12-25T22:00:00Z")
        self.assertEqual(parsed["time"].iloc[2], "2026-12-26T00:00:00Z")
        self.assertAlmostEqual(float(parsed["hp60"].iloc[2]), 1.667, places=3)
        self.assertTrue(pd.isna(parsed["hp60"].iloc[3]))
        self.assertAlmostEqual(float(parsed["hp60"].iloc[4]), 4.333, places=3)

    def test_merge_hp60_preserves_60d_carrington_history_and_replaces_nan(self):
        end_dt = datetime(2026, 12, 26, 2, 0, tzinfo=timezone.utc)
        existing = _make_warm_cache(end_dt - timedelta(hours=3), days=58)
        # Put a NaN on an existing hour that incoming replaces with a real value
        existing.loc[existing.index[-1], "hp60"] = float("nan")
        incoming = fetch_gfz_hp60.parse_gfz_hp60_nowcast_txt(
            "2026 12 25 23.0 23.50 0 0 3.333 18 0\n"
            "2026 12 26 02.0 02.50 0 0 2.667 12 0\n"
        )
        merged = fetch_gfz_hp60._merge_hp60(existing, incoming, keep_days=62)
        ts = pd.to_datetime(merged["time"], utc=True)
        span_days = (ts.max() - ts.min()).total_seconds() / 86400.0
        self.assertGreaterEqual(span_days, 57.5)
        replaced = merged.loc[merged["time"] == "2026-12-25T23:00:00Z", "hp60"].iloc[0]
        self.assertAlmostEqual(float(replaced), 3.333, places=3)

    def test_warm_cache_prefers_nowcast_txt_and_falls_back_to_json(self):
        now = datetime(2026, 12, 26, 6, 0, tzinfo=timezone.utc)
        seen_urls: list[str] = []

        def fake_get(url, **kwargs):
            seen_urls.append(url)
            if url == fetch_gfz_hp60.GFZ_HP60_NOWCAST_URL:
                raise TimeoutError("nowcast timeout")
            if url == fetch_gfz_hp60.GFZ_HP60_JSON_URL:
                return _mock_response(
                    200,
                    json_data={"datetime": ["2026-12-26T05:00:00Z"], "Hp60": [3.0]},
                )
            raise AssertionError(f"Unexpected URL: {url}")

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            _make_warm_cache(now - timedelta(hours=2), days=58).to_csv(raw / "live_hp60_60d.csv", index=False)
            with patch.object(fetch_gfz_hp60.requests, "get", side_effect=fake_get):
                res = fetch_gfz_hp60.fetch_gfz_hp60(raw_dir=raw, now_utc=now, max_retries=1, backoff_sec=0.0)

        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["source"], "kp_gfz_json_7d")
        self.assertEqual(seen_urls, [fetch_gfz_hp60.GFZ_HP60_NOWCAST_URL, fetch_gfz_hp60.GFZ_HP60_JSON_URL])
        self.assertEqual(len(res["attempts"]), 1)

    def test_cold_cache_seeds_json_60d_then_falls_back_to_nowcast_skipping_all_missing(self):
        now = datetime(2026, 12, 26, 6, 0, tzinfo=timezone.utc)
        seen_urls: list[str] = []

        def fake_get(url, **kwargs):
            seen_urls.append(url)
            if "json" in url:
                raise ConnectionError("json unreachable")
            if url == fetch_gfz_hp60.GFZ_HP60_NOWCAST_URL:
                return _mock_response(200, text=SAMPLE_ALL_MISSING_TXT)
            if url == fetch_gfz_hp60.GFZ_POTSDAM_HP60_NOWCAST_URL:
                return _mock_response(200, text=SAMPLE_NOWCAST_TXT)
            raise AssertionError(f"Unexpected URL: {url}")

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            with patch.object(fetch_gfz_hp60.requests, "get", side_effect=fake_get):
                res = fetch_gfz_hp60.fetch_gfz_hp60(raw_dir=raw, now_utc=now, max_retries=1, backoff_sec=0.0)
            self.assertTrue((raw / "live_hp60_60d.csv").is_file())

        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["source"], "kp_gfz_potsdam_nowcast_txt")
        self.assertEqual(
            seen_urls,
            [
                fetch_gfz_hp60.GFZ_HP60_JSON_URL,
                fetch_gfz_hp60.GFZ_POTSDAM_HP60_JSON_URL,
                fetch_gfz_hp60.GFZ_HP60_NOWCAST_URL,
                fetch_gfz_hp60.GFZ_POTSDAM_HP60_NOWCAST_URL,
            ],
        )

    def test_ftp_fallback_and_total_outage_retains_cache(self):
        now = datetime(2026, 12, 26, 6, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            with (
                patch.object(fetch_gfz_hp60.requests, "get", side_effect=TimeoutError("http down")),
                patch.object(fetch_gfz_hp60, "_fetch_gfz_nowcast_ftp", return_value=SAMPLE_NOWCAST_TXT),
            ):
                res = fetch_gfz_hp60.fetch_gfz_hp60(raw_dir=raw, now_utc=now, max_retries=1, backoff_sec=0.0)
            self.assertEqual(res["status"], "OK")
            self.assertEqual(res["source"], "ftp_gfz_nowcast_txt")
            saved_before = (raw / "live_hp60_60d.csv").read_text(encoding="utf-8")

            with (
                patch.object(fetch_gfz_hp60.requests, "get", side_effect=TimeoutError("http down")),
                patch.object(fetch_gfz_hp60, "_fetch_gfz_nowcast_ftp", side_effect=OSError("ftp down")),
            ):
                res_cached = fetch_gfz_hp60.fetch_gfz_hp60(raw_dir=raw, now_utc=now, max_retries=1, backoff_sec=0.0)
            self.assertEqual(res_cached["status"], "CACHED")
            self.assertEqual(res_cached["source"], "cache")
            self.assertEqual((raw / "live_hp60_60d.csv").read_text(encoding="utf-8"), saved_before)

        with tempfile.TemporaryDirectory() as empty_tmp:
            with (
                patch.object(fetch_gfz_hp60.requests, "get", side_effect=TimeoutError("http down")),
                patch.object(fetch_gfz_hp60, "_fetch_gfz_nowcast_ftp", side_effect=OSError("ftp down")),
            ):
                res_deg = fetch_gfz_hp60.fetch_gfz_hp60(raw_dir=Path(empty_tmp), now_utc=now, max_retries=1, backoff_sec=0.0)
            self.assertEqual(res_deg["status"], "DEGRADED")
            self.assertEqual(res_deg["rows"], 0)
            self.assertEqual(res_deg["source"], "none")

    def test_ipv4_epsv_ftp_parses_229_and_227(self):
        client = fetch_gfz_hp60._Ipv4EpsvFTP()
        mock_sock = MagicMock()
        mock_sock.getpeername.return_value = ("139.17.228.114", 21)
        client.sock = mock_sock

        with patch.object(client, "sendcmd", return_value="229 Extended Passive Mode Entered (|||53449|)."):
            self.assertEqual(client.makepasv(), ("139.17.228.114", 53449))
        with patch.object(client, "sendcmd", return_value="227 Entering Passive Mode (139,17,228,114,208,201)."):
            self.assertEqual(client.makepasv(), ("139.17.228.114", 208 * 256 + 201))

    def test_ipv4_pinning_active_on_gfz_and_sdo_and_restored(self):
        orig_fn = urllib3_cn.allowed_gai_family
        observed_families: list[int] = []
        observed_timeouts: list = []
        observed_uas: list[str] = []

        def fake_gfz_get(url, **kwargs):
            observed_families.append(urllib3_cn.allowed_gai_family())
            observed_timeouts.append(kwargs.get("timeout"))
            observed_uas.append((kwargs.get("headers") or {}).get("User-Agent", ""))
            return _mock_response(200, text=SAMPLE_NOWCAST_TXT)

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            _make_warm_cache(datetime(2026, 12, 25, 21, 0, tzinfo=timezone.utc), days=58).to_csv(
                raw / "live_hp60_60d.csv", index=False
            )
            with patch.object(fetch_gfz_hp60.requests, "get", side_effect=fake_gfz_get):
                fetch_gfz_hp60.fetch_gfz_hp60(raw_dir=raw, max_retries=1, backoff_sec=0.0)
        self.assertIs(urllib3_cn.allowed_gai_family, orig_fn)
        self.assertEqual(observed_families, [socket.AF_INET])
        self.assertEqual(observed_timeouts, [http_ipv4.DEFAULT_TIMEOUT])
        self.assertTrue(observed_uas[0].startswith("prism-space-weather-api/"))

        observed_families.clear()
        observed_timeouts.clear()
        observed_uas.clear()
        jpeg_bytes = _make_jpeg_bytes()

        def fake_sdo_get(url, **kwargs):
            observed_families.append(urllib3_cn.allowed_gai_family())
            observed_timeouts.append(kwargs.get("timeout"))
            observed_uas.append((kwargs.get("headers") or {}).get("User-Agent", ""))
            return _mock_response(200, content=jpeg_bytes)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            with patch.object(live_ingest_sdo.requests, "get", side_effect=fake_sdo_get):
                ok = live_ingest_sdo.download_sdo_image("aia_193", "https://sdo.gsfc.nasa.gov/test.jpg", retries=1, delay=0.0, out_dir=out_dir)
            self.assertTrue(ok)
            self.assertEqual((out_dir / "latest_aia_193.jpg").read_bytes(), jpeg_bytes)

            # Corrupt bytes must fail validation and keep prior valid file untouched
            with patch.object(live_ingest_sdo.requests, "get", return_value=_mock_response(200, content=b"not-a-jpeg")):
                ok_bad = live_ingest_sdo.download_sdo_image("aia_193", "https://sdo.gsfc.nasa.gov/test.jpg", retries=1, delay=0.0, out_dir=out_dir)
            self.assertFalse(ok_bad)
            self.assertEqual((out_dir / "latest_aia_193.jpg").read_bytes(), jpeg_bytes)

        self.assertIs(urllib3_cn.allowed_gai_family, orig_fn)
        self.assertEqual(observed_families, [socket.AF_INET])
        self.assertEqual(observed_timeouts, [http_ipv4.DEFAULT_TIMEOUT])
        self.assertEqual(observed_uas, [live_ingest_sdo.USER_AGENT])

    def test_zero_ml_imports_in_fresh_subprocess(self):
        code = textwrap.dedent(
            """
            import sys
            from pipeline import fetch_gfz_hp60, http_ipv4, live_ingest_sdo
            for banned in ("tensorflow", "keras", "lightgbm", "sklearn", "scipy"):
                assert banned not in sys.modules, f"{banned} imported!"
            """
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(BASE_DIR), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
