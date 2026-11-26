"""
Live Ingestion Pipeline: NASA Solar Dynamics Observatory (SDO)
Fetches the latest EUV and Magnetogram imagery for CNN inference with retries and validation.
"""

import io
import time
from pathlib import Path
import requests
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
SDO_DIR = BASE_DIR / "data" / "raw" / "sdo"
SDO_DIR.mkdir(parents=True, exist_ok=True)

ENDPOINTS = {
    "aia_193": "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_512_0193.jpg",
    "hmi_mag": "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_512_HMIB.jpg",
}


def download_sdo_image(name: str, url: str, retries: int = 3, delay: float = 2.0) -> bool:
    """Downloads, verifies, and atomically writes the latest SDO image."""
    print(f"📡 Fetching live SDO {name.upper()} imagery...")
    SDO_DIR.mkdir(parents=True, exist_ok=True)
    latest_path = SDO_DIR / f"latest_{name}.jpg"
    tmp_path = SDO_DIR / f"latest_{name}.jpg.tmp"

    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()

            # Verify valid JPEG image bytes before overwriting cached imagery
            with Image.open(io.BytesIO(r.content)) as im:
                im.verify()

            tmp_path.write_bytes(r.content)
            tmp_path.replace(latest_path)
            print(f"✅ Successfully saved: {latest_path.name}")
            return True
        except (requests.exceptions.RequestException, OSError, ValueError) as e:
            print(f"⚠️ Attempt {attempt + 1}/{retries} failed for SDO {name}: {e}")
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < retries - 1:
                time.sleep(delay)

    print(f"❌ Failed to fetch valid {name} from NASA SDO; retaining prior file if present.")
    return False


def main():
    print("☀️ Initiating Solar Dynamics Observatory Pipeline...")
    for name, url in ENDPOINTS.items():
        download_sdo_image(name, url)
    print("🚀 SDO Visual Ingestion Complete.")


if __name__ == "__main__":
    main()
