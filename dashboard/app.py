# ============================================================
# Live Geomagnetic Storm Dashboard
# ============================================================

from pathlib import Path
import streamlit as st
import pytz
from utils import load_noaa_observed
from components import live_noaa_status

from utils import (
    load_operational_data,
    get_latest_alert,
    recent_window,
    apply_timezone,
)

from components import (
    alert_banner,
    forecast_chart,
    uncertainty_band,
    alert_timeline,
    role_filter, _normalize_kp_display,
    impacts_and_summary_section
)

# ------------------------------------------------------------
# Page config (MUST be first Streamlit call)
# ------------------------------------------------------------
st.set_page_config(
    page_title="Live Geomagnetic Storm Alerts",
    layout="wide",
)

from utils import load_heartbeat

heartbeat = load_heartbeat()
st.write("DEBUG heartbeat value:", heartbeat)

from utils import load_heartbeat

heartbeat = load_heartbeat()

if "last_heartbeat" not in st.session_state:
    st.session_state.last_heartbeat = heartbeat

elif heartbeat != st.session_state.last_heartbeat:
    st.session_state.last_heartbeat = heartbeat
    st.rerun()

if heartbeat:
    st.caption(f"🔁 Data refreshed at: {heartbeat}")
else:
    st.caption("🔁 Data refresh time unavailable")

# import subprocess
# import sys

# @st.cache_resource
# def run_pipeline_once():
#    subprocess.run(
#       [sys.executable, "run_live_pipeline.py"],
#       check=True
#    )

# run_pipeline_once()


# PIPELINE_DONE = Path("data/processed/.pipeline_complete")

# def run_pipeline_once():
#    subprocess.run(
#        [sys.executable, "run_live_pipeline.py"],
#        check=True
#    )
#    PIPELINE_DONE.touch()

# ------------------------------------------------------------
# Run pipeline once (NO reruns, NO cache)
# ------------------------------------------------------------
# if not PIPELINE_DONE.exists():
#    with st.spinner("⏳ Running live space weather pipeline (one-time)..."):
#        run_pipeline_once()

# st.success("✅ Live space weather data ready")

from pathlib import Path
import streamlit as st

REQUIRED_FILES = [
    Path("data/processed/kp_storm_alerts_fused.csv"),
    Path("data/processed/kp_predictions_lead3h_quantiles.csv"),
    Path("data/processed/kp_predictions_lead6h_quantiles.csv"),
]

missing = [p for p in REQUIRED_FILES if not p.exists()]

if missing:
    st.warning("⏳ Live space weather data is being generated.")
    st.caption("Please wait for the pipeline to complete.")
    st.stop()


st.title("🌍 Live Geomagnetic Storm Alert Dashboard")
st.caption("Operational geomagnetic storm monitoring (Kp index)")

# ------------------------------------------------------------
# Timezone selector
# ------------------------------------------------------------
tz_name = st.selectbox(
    "🕒 Select your local time zone",
    ["UTC", "Asia/Kolkata", "Europe/London", "US/Eastern"],
    index=1,
)

# ---------------------------
# Sidebar controls
# ---------------------------
selected_roles = role_filter()

tz = pytz.timezone(tz_name)
st.caption(f"All times shown in **{tz_name}**")

# ============================================================
# Load data (ALREADY cleaned & Kp-capped in utils)
# ============================================================

fused, q3, q6 = load_operational_data(heartbeat)

# ------------------------------------------------------------
# Apply timezone ONCE (display layer only)
# ------------------------------------------------------------
fused = apply_timezone(fused, tz)
q3 = apply_timezone(q3, tz)
q6 = apply_timezone(q6, tz)

if not fused.empty and "time" in fused.columns:
    st.caption(f"🕒 Latest fused timestamp: {fused['time'].iloc[-1]}")

# ============================================================
# CURRENT STATUS
# ============================================================
latest = get_latest_alert(fused)
alert_banner(latest)

sw_obs, kp_obs = load_noaa_observed()
live_noaa_status(sw_obs, kp_obs, tz)

# ============================================================
# FORECAST SECTION
# ============================================================
st.divider()

# Use recent window only — NO resampling, NO re-binning
q3_recent = recent_window(q3, hours=24)
q6_recent = recent_window(q6, hours=24)

forecast_chart(q3_recent, q6_recent, tz)

from components import forecast_validity_countdown

forecast_validity_countdown(q3_recent, tz)

from components import g_scale_forecast

if not q3_recent.empty and "kp_q50" in q3_recent.columns:
    kp_next = _normalize_kp_display(q3_recent["kp_q50"].iloc[-1])
    g_scale_forecast(kp_next, q3_recent, tz)
else:
    st.info("⏳ Waiting for valid +3h forecast data")

from components import timeline_strip

if (
    not q3_recent.empty
    and not q6_recent.empty
    and "kp_q50" in q3_recent.columns
    and "kp_q50" in q6_recent.columns
):
    latest_kp = _normalize_kp_display(q3_recent["kp_q50"].iloc[0])
    kp_3h = _normalize_kp_display(q3_recent["kp_q50"].iloc[-1])
    kp_6h = _normalize_kp_display(q6_recent["kp_q50"].iloc[-1])

    timeline_strip(latest_kp, kp_3h, kp_6h)
else:
    st.info("⏳ Timeline will appear once forecast data is available")

# ============================================================
# UNCERTAINTY (based on +3h forecast only)
# ============================================================
st.divider()

uncertainty_band(q3_recent, tz)

from components import confidence_indicator
confidence_indicator(q3_recent)

from components import kids_space_weather_section

# ============================================================
# KID-FRIENDLY SPACE WEATHER
# ============================================================
kids_space_weather_section(q3_recent, selected_roles)

# ============================================================
# ROLE-BASED IMPACTS & AUTO SUMMARY
# ============================================================

# Current physical Kp (from latest alert)
if latest is not None and "kp" in latest:
    kp_now = latest["kp"] * 0.1
else:
    kp_now = 0.0

impacts_and_summary_section(
    kp_now=kp_now,
    selected_roles=selected_roles
)

# ============================================================
# ALERT TIMELINE
# ============================================================
st.divider()

alert_timeline(fused, rows=96)


st.caption("🔄 Auto-refresh every 5 minutes (live operational feed)")






















