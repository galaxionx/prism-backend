# ============================================================
# Dashboard Utilities — Data Loading & Time Safety
# ============================================================

import pandas as pd
from pathlib import Path
import streamlit as st

import requests
import io
import pandas as pd
import streamlit as st

def read_csv_private(url: str) -> pd.DataFrame:
    token = st.secrets["GH_PAT"]
    headers = {"Authorization": f"token {token}"}

    r = requests.get(url, headers=headers, timeout=10)
    r.raise_for_status()

    return pd.read_csv(io.StringIO(r.text))

# ------------------------------------------------------------
# Data directory
# ------------------------------------------------------------
RAW_BASE = "https://raw.githubusercontent.com/galaxionx/kp-alert-operational/main"

FILES = {
    "fused": f"{RAW_BASE}/data/processed/kp_storm_alerts_fused.csv",
    "q3": f"{RAW_BASE}/data/processed/kp_predictions_lead3h_quantiles.csv",
    "q6": f"{RAW_BASE}/data/processed/kp_predictions_lead6h_quantiles.csv",
}

def ensure_time_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure a 'time' column exists.
    Accepts common alternatives safely.
    """
    if df.empty:
        return df

    if "time" in df.columns:
        return df

    for candidate in ["timestamp", "datetime", "valid_time"]:
        if candidate in df.columns:
            df = df.rename(columns={candidate: "time"})
            return df

    # If time is the index
    if df.index.name in ["time", "timestamp", "datetime"]:
        df = df.reset_index().rename(columns={df.index.name: "time"})
        return df

    return df


# Safe CSV loader

import io
import requests

def _safe_read_csv(url: str) -> pd.DataFrame:
    token = st.secrets.get("GH_PAT")
    if not token:
        st.error("❌ GH_PAT not set in Streamlit secrets")
        return pd.DataFrame()

    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3.raw"
    }

    try:
        r = requests.get(url, headers=headers, timeout=15)
        r.raise_for_status()

        # 👇 THIS is the critical fix
        return pd.read_csv(io.StringIO(r.text))

    except Exception as e:
        st.error(f"❌ Failed to load CSV from GitHub: {e}")
        return pd.DataFrame()
# ------------------------------------------------------------
# Cached loader (NO side effects)
# ------------------------------------------------------------
@st.cache_data(ttl=60)
def load_operational_data(heartbeat: str):
    print("🔥 LOAD_OP_DATA EXECUTED with heartbeat =", heartbeat)
    fused = ensure_time_column(_safe_read_csv(FILES["fused"]))
    q3    = ensure_time_column(_safe_read_csv(FILES["q3"]))
    q6    = ensure_time_column(_safe_read_csv(FILES["q6"]))

    for df in (fused, q3, q6):
        if not df.empty and "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
            df.dropna(subset=["time"], inplace=True)
            df.sort_values("time", inplace=True)
            df.reset_index(drop=True, inplace=True)

    return fused, q3, q6   

# ------------------------------------------------------------
# Latest alert helper
# ------------------------------------------------------------
def get_latest_alert(fused_df: pd.DataFrame):
    if fused_df.empty:
        return None
    return fused_df.iloc[-1]

# ------------------------------------------------------------
# Recent window helper (pure, no mutation)
# ------------------------------------------------------------
def recent_window(df: pd.DataFrame, hours=24):
    if df.empty or "time" not in df.columns:
        return df

    cutoff = df["time"].max() - pd.Timedelta(hours=hours)
    return df[df["time"] >= cutoff].copy()

# ------------------------------------------------------------
# Timezone conversion helper (DISPLAY ONLY)
# ------------------------------------------------------------
def apply_timezone(df: pd.DataFrame, tz):
    if df.empty or "time" not in df.columns:
        return df

    out = df.copy()

    # Time is guaranteed UTC from loader
    out["time"] = out["time"].dt.tz_convert(tz)

    return out

from datetime import datetime
import pytz

def future_only(df: pd.DataFrame, tz):
    """
    Keep only forecast points strictly in the future.
    """
    now = datetime.now(tz)
    return df[df["time"] >= now].copy()

# ===============================
# Audience impact filtering
# ===============================

ROLE_IMPACTS = {
    "Student": ["aurora"],
    "Radio Operator": ["hf_radio"],
    "Satellite Operator": ["satellites", "gps"],
    "Aviation": ["gps", "hf_radio"],
}

def filter_impacts_by_role(selected_roles, all_impacts):
    if not selected_roles:
        return all_impacts

    allowed = set()
    for role in selected_roles:
        allowed.update(ROLE_IMPACTS.get(role, []))

    return {
        k: v for k, v in all_impacts.items()
        if k in allowed
    }

# ===============================
# Impact & Cause Knowledge Base
# ===============================

IMPACTS = {
    "aurora": "Auroras may be visible at higher latitudes",
    "gps": "GPS accuracy may degrade slightly",
    "hf_radio": "HF radio communication may be disrupted",
    "satellites": "Satellite drag may increase",
}

CAUSES = {
    "calm": "Solar wind is weak and Earth’s magnetic field is stable",
    "active": "Solar wind speed is increasing and interacting with Earth’s magnetosphere",
    "storm": "A geomagnetic storm is driven by strong solar wind or CME impact",
}

def load_noaa_observed():
    try:
        sw = read_csv_private(
            "https://raw.githubusercontent.com/galaxionx/kp-alert-operational/main/data/raw/live_solarwind.csv"
        )
        kp = read_csv_private(
            "https://raw.githubusercontent.com/galaxionx/kp-alert-operational/main/data/raw/live_kp_observed.csv"
        )

        sw["time"] = pd.to_datetime(sw["time"], utc=True)
        kp["time"] = pd.to_datetime(kp["time"], utc=True)

        sw.sort_values("time", inplace=True)
        kp.sort_values("time", inplace=True)

        return sw.iloc[-1], kp.iloc[-1]

    except Exception as e:
        st.warning("NOAA live data unavailable")
        return None, None

def kp_to_g_scale(kp):
    if kp < 5:
        return "G0 (Quiet)"
    elif kp == 5:
        return "G1 (Minor)"
    elif kp == 6:
        return "G2 (Moderate)"
    elif kp == 7:
        return "G3 (Strong)"
    elif kp == 8:
        return "G4 (Severe)"
    else:

        return "G5 (Extreme)"

from pathlib import Path
import os
import requests
import streamlit as st

def load_heartbeat():
    token = st.secrets.get("GH_PAT")
    headers = {"Authorization": f"token {token}"}

    url = "https://raw.githubusercontent.com/galaxionx/kp-alert-operational/main/dashboard/heartbeat.txt"

    try:
        r = requests.get(url, headers=headers, timeout=10)
        r.raise_for_status()
        return r.text.strip()
    except Exception:
        return None





















