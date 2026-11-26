# ============================================================
# Dashboard UI Components (FIXED & PHYSICALLY VALID)
# ============================================================

import streamlit as st
import pandas as pd
import altair as alt
from utils import kp_to_g_scale

from utils import (
     future_only

)

# ------------------------------------------------------------
# INTERNAL: Convert raw model output → valid Kp scale
# ------------------------------------------------------------
def _normalize_kp(series):
    """
    Convert model output (Ap-like) to estimated Kp.
    Display-only physical scaling.
    """
    return (series.astype(float) * 0.1).clip(0, 9)


# ------------------------------------------------------------
# Alert banner
# ------------------------------------------------------------
def alert_banner(alert_row):
    if alert_row is None:
        st.error("No alert data available")
        return

    ALERT_INFO = {
        "LOW": ("🟢 LOW", "Space weather is calm. No impacts expected."),
        "WATCH": ("🟡 WATCH", "A geomagnetic disturbance is possible. Stay informed."),
        "WARNING": ("🟠 WARNING", "A geomagnetic storm is likely. Minor disruptions possible."),
        "SEVERE": ("🔴 SEVERE", "Strong geomagnetic storm expected. Impacts likely."),
    }

    level = alert_row["storm_alert_fused"]
    label, explanation = ALERT_INFO.get(level, ("UNKNOWN", "Status unclear"))

    st.subheader("🚨 Current Space Weather Status")
    st.markdown(f"## {label}")
    st.info(explanation)
    st.caption(f"Forecast issued at: {alert_row['time']}")


# ------------------------------------------------------------
# Forecast line chart
# ------------------------------------------------------------
def forecast_chart(q3: pd.DataFrame, q6: pd.DataFrame, tz):
    if q3.empty or q6.empty:
        st.warning("Forecast data unavailable")
        return

    # Keep only FUTURE forecasts
    q3 = future_only(q3, tz)
    q6 = future_only(q6, tz)

    if q3.empty and q6.empty:
        st.info("No future forecast data available yet.")
        return

    q3c = pd.DataFrame({
        "time": q3["time"],
        "Kp": _normalize_kp(q3["kp_q50"]),
        "Forecast": "Kp +3h"
    })

    q6c = pd.DataFrame({
        "time": q6["time"],
        "Kp": _normalize_kp(q6["kp_q50"]),
        "Forecast": "Kp +6h"
    })

    df = pd.concat([q3c, q6c], ignore_index=True)

    chart = alt.Chart(df).mark_line(strokeWidth=2.5).encode(
        x=alt.X(
            "time:T",
            title="Time",
            axis=alt.Axis(format="%H:%M", labelAngle=0)
        ),
        y=alt.Y(
            "Kp:Q",
            title="Kp Index",
            scale=alt.Scale(domain=[0, 9])
        ),
        color=alt.Color(
            "Forecast:N",
            legend=alt.Legend(title="Forecast Horizon")
        )
    ).properties(height=320)

    st.subheader("📈 Kp Forecast (Next Hours)")
    st.caption("Only future forecast points are shown")
    st.caption("+3h = near-term outlook • +6h = extended outlook")

    st.altair_chart(chart, use_container_width=True)


# ------------------------------------------------------------
# Forecast uncertainty band (+3h)
# ------------------------------------------------------------
def uncertainty_band(q3: pd.DataFrame, tz):
    if q3.empty:
        st.warning("Uncertainty data unavailable")
        return

    q3 = future_only(q3, tz)

    if q3.empty:
        st.info("No future uncertainty data available yet.")
        return

    df = pd.DataFrame({
        "time": q3["time"].head(24),
        "q10": _normalize_kp(q3["kp_q10"].head(24)),
        "q50": _normalize_kp(q3["kp_q50"].head(24)),
        "q90": _normalize_kp(q3["kp_q90"].head(24)),
    })

    band = alt.Chart(df).mark_area(
        opacity=0.35,
        color="#60a5fa"
    ).encode(
        x=alt.X("time:T", title="Time", axis=alt.Axis(format="%H:%M")),
        y="q10:Q",
        y2="q90:Q"
    )

    median = alt.Chart(df).mark_line(
        color="#e5e7eb",
        strokeWidth=2.5
    ).encode(
        x="time:T",
        y="q50:Q"
    )

    st.subheader("📊 Forecast Uncertainty (+3h)")
    st.altair_chart((band + median).properties(height=260),
                    use_container_width=True)

    st.caption("Shaded region = uncertainty (10–90%) • Line = expected Kp")

from datetime import datetime

def forecast_validity_countdown(q3: pd.DataFrame, tz):
    if q3.empty:
        return

    now = datetime.now(tz)
    last_time = q3["time"].max()

    remaining = (last_time - now).total_seconds() / 60

    if remaining <= 0:
        st.warning("⏳ Forecast expired — waiting for next update")
    else:
        st.info(f"⏳ Forecast valid for **~{int(remaining)} minutes**")

# ------------------------------------------------------------
# Alert timeline table
# ------------------------------------------------------------
def alert_timeline(fused: pd.DataFrame, rows=96):
    if fused.empty:
        st.warning("No alert timeline available")
        return

    st.subheader("⏱️ Alert Timeline (Recent)")
    st.dataframe(
        fused.tail(rows)[["time", "storm_alert_fused"]],
        use_container_width=True
    )

def timeline_strip(latest_kp, kp_3h, kp_6h):
    st.subheader("🕒 Space Weather Timeline")

    cols = st.columns(3)

    def box(col, title, kp):
        col.metric(
            label=title,
            value=f"Kp ≈ {kp:.1f}",
        )

    box(cols[0], "Now", latest_kp)
    box(cols[1], "+3 Hours", kp_3h)
    box(cols[2], "+6 Hours", kp_6h)

def confidence_indicator(q3: pd.DataFrame):
    if q3.empty:
        return

    spread = (
        _normalize_kp(q3["kp_q90"].iloc[-1]) -
        _normalize_kp(q3["kp_q10"].iloc[-1])
    )

    if spread < 1.5:
        st.success("🟢 High confidence forecast")
    elif spread < 3:
        st.warning("🟡 Medium confidence forecast")
    else:
        st.error("🔴 Low confidence — conditions unstable")

def _normalize_kp_display(kp):
    """
    Convert model-space Kp to physical NOAA Kp:
    - model output is ~0–90
    - physical Kp is 0–9
    """
    try:
        kp_phys = 0.1 * float(kp)
    except Exception:
        return 0.0

    return max(0.0, min(9.0, kp_phys))

# ============================================================
# Kid-Friendly Space Weather Explainer
# ============================================================

def kids_space_weather_section(q3: pd.DataFrame, selected_roles):
    if q3.empty:
        st.info("No future space weather forecast available yet.")
        return

    st.divider()
    st.subheader("🧒 Space Weather – Easy to Understand")

    # --- Kp explanation scale ---
    KID_SCALE = [
        (0, 2, "😴 Calm Space", "Everything is quiet and normal"),
        (2, 4, "🙂 Slight Activity", "Space is a little active, but safe"),
        (4, 6, "😬 Unsettled Space", "Small effects may happen"),
        (6, 8, "😠 Stormy Space", "Radio & GPS issues possible"),
        (8, 9, "🔥 Extreme Storm", "Strong space storm ongoing"),
    ]

    def explain_kp(kp):
        for lo, hi, title, msg in KID_SCALE:
            if lo <= kp < hi:
                return title, msg
        return "🤔 Unknown", "Space weather unclear"

    # --- Use latest +3h median forecast ---
    kp_next = _normalize_kp_display(q3["kp_q50"].iloc[-1])
    title, msg = explain_kp(kp_next)

    # --- Big visual status ---
    st.markdown(f"### {title}")
    st.caption(msg)

    # --- Progress bar (kids LOVE this) ---
    st.progress(
        min(kp_next / 9.0, 1.0),
        text=f"Space activity level (Kp ≈ {kp_next:.1f})"
    )

    # --- Emoji timeline ---
    st.subheader("🕒 How Space Will Feel ~3 Hours From Now")

    def emoji_map(kp):
        return (
            "😴" if kp < 2 else
            "🙂" if kp < 4 else
            "😬" if kp < 6 else
            "😠" if kp < 8 else
            "🔥"
        )

    timeline = q3.tail(6)[["time", "kp_q50"]].copy()
    timeline["Time"] = timeline["time"].dt.strftime("%H:%M")
    timeline["kp_display"] = timeline["kp_q50"].apply(_normalize_kp_display)
    timeline["Feeling"] = timeline["kp_display"].apply(emoji_map)

    st.table(timeline[["Time", "Feeling"]])

# ===============================
# Audience selector
# ===============================

def role_filter():
    return st.multiselect(
        "👥 Who should care?",
        ["Student", "Radio Operator", "Satellite Operator", "Aviation"],
        help="Filter impacts based on audience"
    )

# ============================================================
# Role-based Impacts + Auto Summary
# ============================================================

def impacts_and_summary_section(kp_now, selected_roles):
    from utils import IMPACTS, CAUSES, filter_impacts_by_role

    st.subheader("🎯 Who Should Care & Why")

    # --- Filter impacts ---
    filtered_impacts = filter_impacts_by_role(selected_roles, IMPACTS)

    if not filtered_impacts:
        st.info("No significant impacts expected for the selected audience.")
    else:
        for text in filtered_impacts.values():
            st.markdown(f"• {text}")

    # --- Auto-generated cause summary ---
    st.subheader("💡 Why is space weather changing?")

    if kp_now < 3:
        cause = CAUSES["calm"]
    elif kp_now < 5:
        cause = CAUSES["active"]
    else:
        cause = CAUSES["storm"]

    st.caption(cause)

def live_noaa_status(solarwind_row, kp_row, tz):
    st.subheader("🛰️ Live NOAA Observations (Verified)")

    if solarwind_row is None or kp_row is None:
        st.warning("Live NOAA data temporarily unavailable")
        return

    verified_time = solarwind_row["time"].tz_convert(tz)

    cols = st.columns(4)

    cols[0].metric(
        "Observed Kp",
        f"{kp_row['kp']:.1f}"
    )

    cols[1].metric(
        "Solar Wind Speed",
        f"{solarwind_row['speed']:.0f} km/s"
    )

    cols[2].metric(
        "Magnetic Bz",
        f"{solarwind_row['bz_gsm']:.1f} nT"
    )

    cols[3].metric(
        "Verified At",
        verified_time.strftime("%d %b %Y • %H:%M %Z")
    )

    st.caption("This data is directly measured by NOAA spacecraft (not predicted)")

def g_scale_forecast(kp_forecast, q3, tz):
    g = kp_to_g_scale(round(kp_forecast))

    valid_until = q3["time"].max().tz_convert(tz)

    st.subheader("🌐 NOAA G-Scale Storm Level")
    st.metric(
        label="Expected Geomagnetic Storm Level",
        value=g
    )

    st.caption(
        f"Expected to remain at this level until "
        f"**{valid_until.strftime('%d %b %Y • %H:%M %Z')}**"
    )