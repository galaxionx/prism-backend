"""
Central configuration for Space Weather Ops pipeline
Live TCN Deep Learning Architecture
"""

from pathlib import Path

# ============================
# Project root & Directories
# ============================
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"

# Ensure directories exist
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ============================
# Live Pipeline Files
# ============================
LIVE_SOLARWIND = RAW_DIR / "live_solarwind.csv"
LIVE_FEATURES = PROCESSED_DIR / "omni_features_live.csv"
FUSED_ALERTS = PROCESSED_DIR / "kp_storm_alerts_fused.csv"

# ============================
# NOAA G-Scale Thresholds
# ============================
STORM_THRESHOLDS = {
    "SEVERE": 7.0,  # G3 - G5
    "WARNING": 5.0, # G1 - G2
    "WATCH": 4.0,   # Active Conditions
}

# ============================
# Pipeline Settings
# ============================
CADENCE_MIN = 60
RANDOM_SEED = 42