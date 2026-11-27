"""Phase 3 Backend Cybersecurity Hardening & Integrity Verification Tests."""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import api
from pipeline import model_loader


def _fake_request(
    *,
    path: str = "/api/sync",
    method: str = "POST",
    client_host: str = "127.0.0.1",
    headers: dict[str, str] | None = None,
    scheme: str = "http",
):
    hdrs = {k.lower(): v for k, v in (headers or {}).items()}
    return SimpleNamespace(
        url=SimpleNamespace(path=path, scheme=scheme),
        method=method,
        client=SimpleNamespace(host=client_host),
        headers=hdrs,
    )


class TestSecurityControls(unittest.TestCase):
    def setUp(self):
        with api._rate_lock:
            api._rate_buckets.clear()
        with api._sync_lock:
            api._is_syncing = False
            api._last_sync_started_epoch = 0.0

    def test_cors_never_allows_wildcard_and_defaults_to_localhost(self):
        with patch.dict(os.environ, {"PRISM_ALLOWED_ORIGINS": "*,https://prism.space/"}, clear=False):
            origins = api._parse_allowed_origins()
            self.assertEqual(origins, ["https://prism.space"])
            self.assertNotIn("*", origins)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PRISM_ALLOWED_ORIGINS", None)
            defaults = api._parse_allowed_origins()
            self.assertIn("http://localhost:3000", defaults)
            self.assertIn("http://[::1]:3000", defaults)
            self.assertNotIn("*", defaults)

    def test_sync_authorization_modes(self):
        # 1. Production with unset token fails closed (403)
        with patch.dict(os.environ, {"PRISM_ENV": "production", "PRISM_SYNC_TOKEN": ""}, clear=False):
            with self.assertRaises(HTTPException) as ctx:
                api._authorize_sync(_fake_request(client_host="127.0.0.1"))
            self.assertEqual(ctx.exception.status_code, 403)

        # 2. Token configured -> missing or wrong token raises 401, valid token succeeds
        with patch.dict(os.environ, {"PRISM_ENV": "production", "PRISM_SYNC_TOKEN": "super-secret-ops-key"}, clear=False):
            with self.assertRaises(HTTPException) as ctx:
                api._authorize_sync(_fake_request(client_host="203.0.113.10"))
            self.assertEqual(ctx.exception.status_code, 401)

            with self.assertRaises(HTTPException) as ctx:
                api._authorize_sync(
                    _fake_request(client_host="203.0.113.10", headers={"X-API-Key": "wrong"})
                )
            self.assertEqual(ctx.exception.status_code, 401)

            api._authorize_sync(
                _fake_request(client_host="203.0.113.10", headers={"X-API-Key": "super-secret-ops-key"})
            )
            api._authorize_sync(
                _fake_request(
                    client_host="203.0.113.10",
                    headers={"Authorization": "Bearer super-secret-ops-key"},
                )
            )

        # 3. Dev mode without token allows loopback (including IPv4-mapped IPv6) only, blocks remote
        with patch.dict(os.environ, {"PRISM_ENV": "development", "PRISM_SYNC_TOKEN": ""}, clear=False):
            api._authorize_sync(_fake_request(client_host="127.0.0.1"))
            api._authorize_sync(_fake_request(client_host="::ffff:127.0.0.1"))
            with self.assertRaises(HTTPException) as ctx:
                api._authorize_sync(_fake_request(client_host="198.51.100.42"))
            self.assertEqual(ctx.exception.status_code, 403)

    def test_rate_limiter_and_sync_cooldown(self):
        for _ in range(3):
            ok, retry = api._check_rate_limit("test-bucket", "10.0.0.5", limit=3, window_sec=60.0)
            self.assertTrue(ok)
            self.assertEqual(retry, 0)

        ok, retry = api._check_rate_limit("test-bucket", "10.0.0.5", limit=3, window_sec=60.0)
        self.assertFalse(ok)
        self.assertGreaterEqual(retry, 1)

        with patch.dict(
            os.environ,
            {"PRISM_ENV": "development", "PRISM_SYNC_TOKEN": "", "PRISM_SYNC_COOLDOWN_SEC": "60"},
            clear=False,
        ):
            with patch.object(api.threading, "Thread") as fake_thread:
                res = api.trigger_sync(_fake_request(client_host="127.0.0.1"))
                self.assertEqual(res["status"], "started")
                fake_thread.return_value.start.assert_called_once()

            # Reset _is_syncing as if background run finished immediately; cooldown must still block
            with api._sync_lock:
                api._is_syncing = False
            with self.assertRaises(HTTPException) as ctx:
                api.trigger_sync(_fake_request(client_host="127.0.0.1"))
            self.assertEqual(ctx.exception.status_code, 429)
            self.assertIn("Retry-After", ctx.exception.headers)

    def test_error_redaction_and_sdo_path_containment(self):
        with patch("run_live_pipeline.run_pipeline", side_effect=RuntimeError("C:\\secret\\path\\db_pass")):
            api._run_pipeline_bg()
        health = api.get_health()
        err_msg = health["sync_state"]["error"] or ""
        self.assertNotIn("secret", err_msg.lower())
        self.assertNotIn("db_pass", err_msg.lower())

        with self.assertRaises(HTTPException) as ctx:
            api.get_sdo_image("../../etc/passwd")
        self.assertEqual(ctx.exception.status_code, 404)

    def test_model_artifact_checksum_verification(self):
        manifest_path = BASE_DIR / "models" / "artifact_checksums.json"
        if manifest_path.exists():
            scaler_path = BASE_DIR / "models" / "omni_scaler.pkl"
            if scaler_path.exists():
                self.assertTrue(model_loader.verify_artifact_sha256(scaler_path, manifest_path))

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            target = d / "sample.pkl"
            target.write_bytes(b"legitimate-weights")
            digest = hashlib.sha256(b"legitimate-weights").hexdigest()
            mpath = d / "artifact_checksums.json"
            mpath.write_text(json.dumps({"sample.pkl": digest}), encoding="utf-8")

            self.assertTrue(model_loader.verify_artifact_sha256(target, mpath))

            target.write_bytes(b"tampered-pickle-payload")
            with self.assertRaises(ValueError):
                model_loader.verify_artifact_sha256(target, mpath)


if __name__ == "__main__":
    unittest.main(verbosity=2)
