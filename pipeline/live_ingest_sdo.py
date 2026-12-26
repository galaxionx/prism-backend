"""
Live Ingestion Pipeline: NASA Solar Dynamics Observatory (SDO)
Fetches the latest EUV and Magnetogram imagery for CNN inference using
IPv4-pinned requests (avoiding `[Errno 101]` on IPv4-only Linux runners),
explicit connect/read timeouts, retries with backoff, and JPEG verification.
"""

from __future__ import annotations

import io
from pathlib import Path
import time
from typing import Any

from PIL import Image
import requests

from pipeline.http_ipv4 import DEFAULT_TIMEOUT, create_ipv4_session, get_with_ipv4_retry

BASE_DIR = Path(__file__).resolve().parents[1]
SDO_DIR = BASE_DIR / "data" / "raw" / "sdo"
SDO_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "prism-space-weather-api/sdo-v4.0"

ENDPOINTS = {
    "aia_193": "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_512_0193.jpg",
    "hmi_mag": "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_512_HMIB.jpg",
}


def download_sdo_image(
    name: str,
    url: str,
    retries: int = 3,
    delay: float = 1.5,
    *,
    timeout: tuple[float, float] | float = DEFAULT_TIMEOUT,
    session: requests.Session | None = None,
    out_dir: Path | None = None,
) -> bool:
    """Downloads (IPv4-pinned), verifies JPEG bytes, and atomically writes the latest SDO image."""
    print(f"Fetching live SDO {name.upper()} imagery...")
    target_dir = Path(out_dir) if out_dir is not None else SDO_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    latest_path = target_dir / f"latest_{name}.jpg"
    tmp_path = target_dir / f"latest_{name}.jpg.tmp"

    getter = session.get if session is not None else requests.get
    headers: dict[str, str] | None = None if session is not None else {"User-Agent": USER_AGENT}
    attempts = max(1, int(retries))

    for attempt in range(attempts):
        resp, err = get_with_ipv4_retry(
            url,
            getter=getter,
            headers=headers,
            timeout=timeout,
            max_retries=1,
            backoff_sec=0.0,
        )
        if resp is None:
            print(f"Attempt {attempt + 1}/{attempts} failed for SDO {name}: {err}")
        else:
            try:
                # Verify valid JPEG image bytes before overwriting cached imagery
                with Image.open(io.BytesIO(resp.content)) as im:
                    im.verify()

                tmp_path.write_bytes(resp.content)
                tmp_path.replace(latest_path)
                print(f"Saved: {latest_path.name} ({len(resp.content)} bytes)")
                return True
            except (OSError, ValueError) as exc:
                print(f"Attempt {attempt + 1}/{attempts} invalid JPEG for SDO {name}: {exc}")
                tmp_path.unlink(missing_ok=True)

        if attempt < attempts - 1 and delay > 0:
            time.sleep(delay * (attempt + 1))

    print(f"Failed to fetch valid {name} from NASA SDO; retaining prior file if present.")
    return False


def main(out_dir: Path | None = None) -> dict[str, Any]:
    print("Initiating Solar Dynamics Observatory Pipeline (IPv4)...")
    results: dict[str, bool] = {}
    with create_ipv4_session(USER_AGENT) as session:
        for name, url in ENDPOINTS.items():
            results[name] = download_sdo_image(name, url, session=session, out_dir=out_dir)
    print("SDO Visual Ingestion Complete.")
    return results


if __name__ == "__main__":
    main()
