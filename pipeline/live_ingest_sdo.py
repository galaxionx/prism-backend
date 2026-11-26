"""
Live Ingestion Pipeline: NASA Solar Dynamics Observatory (SDO)
Fetches the latest EUV and Magnetogram imagery for CNN inference.
"""

import requests
from pathlib import Path
from datetime import datetime

# ============================
# Paths & Configuration
# ============================
BASE_DIR = Path(__file__).resolve().parents[1]
SDO_DIR = BASE_DIR / "data" / "raw" / "sdo"

# Ensure the image directory exists
SDO_DIR.mkdir(parents=True, exist_ok=True)

# NASA SDO Direct Image Endpoints (512x512 resolution is optimal for CNNs)
ENDPOINTS = {
    "aia_193": "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_512_0193.jpg",
    "hmi_mag": "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_512_HMIB.jpg"
}

def download_sdo_image(name, url):
    """Downloads the latest SDO image and saves it with a timestamped and 'latest' tag."""
    print(f"📡 Fetching live SDO {name.upper()} imagery...")
    
    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        
        # Save as the 'latest' file for the pipeline to read
        latest_path = SDO_DIR / f"latest_{name}.jpg"
        with open(latest_path, "wb") as f:
            f.write(r.content)
            
        print(f"✅ Successfully saved: {latest_path.name}")
        
    except requests.exceptions.RequestException as e:
        print(f"❌ Failed to fetch {name} from NASA SDO: {e}")

def main():
    print("☀️ Initiating Solar Dynamics Observatory Pipeline...")
    
    for name, url in ENDPOINTS.items():
        download_sdo_image(name, url)
        
    print("🚀 SDO Visual Ingestion Complete.")

if __name__ == "__main__":
    main()