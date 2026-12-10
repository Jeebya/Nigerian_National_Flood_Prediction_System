"""
Nigerian National Flood Prediction System (pilot)

What is real in this version:
  - Rainfall (past 7 days + 7-day forecast), soil moisture and elevation
    come live from the Open-Meteo forecast API for the chosen location.
  - The risk indicator is a transparent rainfall/soil-moisture rule,
    not a trained model. Thresholds are pilot values to be calibrated
    with NiMet and NIHSA.

What is still demo data (clearly labelled in the UI):
  - Risk zones on the map.

SMS dispatch is locked behind DISPATCH_PASSWORD (set in Space Secrets).
"""

import hashlib
import hmac
import os
import re
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="Nigerian National Flood Prediction System",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
RISK_COLORS = {"Low": "#2E7D32", "Medium": "#E65100", "High": "#C62828"}
RISK_ORDER = ["Low", "Medium", "High"]

# Pilot thresholds (mm of rain in 24 h). To be calibrated with NiMet/NIHSA.
RAIN_MEDIUM_MM = 25.0
RAIN_HIGH_MM = 65.0
# Topsoil this wet (m³/m³) cannot absorb much more rain, so risk is raised one level.
SOIL_SATURATED = 0.35

SMS_MAX_CHARS = 160
SMS_MAX_RECIPIENTS = 20
SMS_COOLDOWN_SECONDS = 60

# State capitals, used when no postcode is given.
STATE_CAPITALS = {
    "Abia": ("Umuahia", 5.5250, 7.4944), "Adamawa": ("Yola", 9.2035, 12.4954),
    "Akwa Ibom": ("Uyo", 5.0377, 7.9128), "Anambra": ("Awka", 6.2104, 7.0741),
    "Bauchi": ("Bauchi", 10.3158, 9.8442), "Bayelsa": ("Yenagoa", 4.9267, 6.2676),
    "Benue": ("Makurdi", 7.7337, 8.5214), "Borno": ("Maiduguri", 11.8311, 13.1510),
    "Cross River": ("Calabar", 4.9757, 8.3417), "Delta": ("Asaba", 6.1980, 6.7319),
    "Ebonyi": ("Abakaliki", 6.3249, 8.1137), "Edo": ("Benin City", 6.3350, 5.6037),
    "Ekiti": ("Ado-Ekiti", 7.6211, 5.2214), "Enugu": ("Enugu", 6.4584, 7.5464),
    "FCT": ("Abuja", 9.0765, 7.3986), "Gombe": ("Gombe", 10.2897, 11.1673),
    "Imo": ("Owerri", 5.4836, 7.0333), "Jigawa": ("Dutse", 11.7562, 9.3389),
    "Kaduna": ("Kaduna", 10.5105, 7.4165), "Kano": ("Kano", 12.0022, 8.5920),
    "Katsina": ("Katsina", 12.9908, 7.6018), "Kebbi": ("Birnin Kebbi", 12.4539, 4.1975),
    "Kogi": ("Lokoja", 7.8023, 6.7333), "Kwara": ("Ilorin", 8.4966, 4.5421),
    "Lagos": ("Ikeja", 6.6018, 3.3515), "Nasarawa": ("Lafia", 8.4939, 8.5150),
    "Niger": ("Minna", 9.6139, 6.5569), "Ogun": ("Abeokuta", 7.1475, 3.3619),
    "Ondo": ("Akure", 7.2571, 5.2058), "Osun": ("Osogbo", 7.7827, 4.5418),
    "Oyo": ("Ibadan", 7.3775, 3.9470), "Plateau": ("Jos", 9.8965, 8.8583),
    "Rivers": ("Port Harcourt", 4.8156, 7.0498), "Sokoto": ("Sokoto", 13.0059, 5.2476),
    "Taraba": ("Jalingo", 8.8937, 11.3596), "Yobe": ("Damaturu", 11.7470, 11.9608),
    "Zamfara": ("Gusau", 12.1628, 6.6614),
}
STATES = sorted(STATE_CAPITALS)

# Known postcode prefixes (first 3 digits). Extend from the NIPOST directory.
POSTCODE_PREFIXES = {
    "700": ("Kano", "Kano Municipal", 11.9964, 8.5167),
    "820": ("Katsina", "Funtua", 11.5233, 7.3081),
    "821": ("Katsina", "Bakori", 11.6667, 7.4167),
    "900": ("FCT", "Abuja Municipal", 9.0765, 7.3986),
    "100": ("Lagos", "Ikeja", 6.6018, 3.3515),
    "400": ("Enugu", "Enugu North", 6.4584, 7.5464),
}

# Project watch list of LGAs with a history of flooding. Check against the
# current NIHSA Annual Flood Outlook before each season.
WATCH_LIST = {
    "Katsina": ["Malumfashi", "Funtua", "Bakori", "Jibia"],
    "Kano": ["Kano Municipal", "Warawa", "Wudil", "Gezawa"],
    "Kogi": ["Lokoja", "Ibaji"],
    "Kebbi": ["Argungu", "Birnin Kebbi", "Bagudo"],
}

CUSTOM_CSS = """
<style>
  .main-header {font-size: 2.1rem; font-weight: 700; margin-bottom: 0.1rem;}
  .sub-header {color: #6b7280; font-size: 0.95rem; margin-bottom: 1.2rem;}
  div[data-testid="stMetric"] {
      background-color: rgba(127,127,127,0.06);
      border-radius: 10px; padding: 0.9rem 1rem;
  }
  footer {visibility: hidden;}
</style>
"""


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def stable_seed(text: str) -> int:
    return int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)


def resolve_postcode(postcode: str):
    """Return location for a 6-digit postcode, or None if unknown/invalid."""
    code = postcode.strip()
    if not re.fullmatch(r"\d{6}", code):
        return None
    match = POSTCODE_PREFIXES.get(code[:3])
    if not match:
        return None
    state, lga, lat, lon = match
    return {"postcode": code, "state": state, "place": lga, "lat": lat, "lon": lon}


def location_for_state(state: str):
    city, lat, lon = STATE_CAPITALS[state]
    return {"postcode": None, "state": state, "place": city, "lat": lat, "lon": lon}


def classify(rain_mm, soil=None) -> str:
    """Rule-based indicator: rainfall level, raised one step if soil is saturated."""
    if rain_mm is None:
        return "Unknown"
    level = 2 if rain_mm >= RAIN_HIGH_MM else 1 if rain_mm >= RAIN_MEDIUM_MM else 0
    if soil is not None and soil >= SOIL_SATURATED and level < 2:
        level += 1
    return RISK_ORDER[level]


def on_watch_list(state: str, place: str) -> bool:
    return any(lga.lower() in place.lower() for lga in WATCH_LIST.get(state, []))


def normalise_ng_number(raw: str):
    """Return +234XXXXXXXXXX or None if not a valid Nigerian mobile number."""
    digits = re.sub(r"\D", "", raw)
    if digits.startswith("234"):
        digits = digits[3:]
    digits = digits.lstrip("0")
    if len(digits) != 10 or digits[0] not in "789":
        return None
    return "+234" + digits


# -----------------------------------------------------------------------------
# Data (cached)
# -----------------------------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_weather(lat: float, lon: float):
    """Live data from Open-Meteo. Returns None if the service can't be reached."""
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "daily": "precipitation_sum",
                "hourly": "soil_moisture_0_to_1cm",
                "past_days": 7, "forecast_days": 7,
                "timezone": "Africa/Lagos",
            },
            timeout=8,
        )
        r.raise_for_status()
        js = r.json()
    except (requests.RequestException, ValueError):
        return None

    daily = pd.DataFrame({
        "date": pd.to_datetime(js["daily"]["time"]),
        "rain_mm": js["daily"]["precipitation_sum"],
    })
    daily["rain_mm"] = pd.to_numeric(daily["rain_mm"], errors="coerce")

    hourly = pd.DataFrame({
        "time": pd.to_datetime(js["hourly"]["time"]),
        "soil": pd.to_numeric(js["hourly"]["soil_moisture_0_to_1cm"], errors="coerce"),
    })
    hourly["date"] = hourly["time"].dt.normalize()
    soil_daily = hourly.groupby("date")["soil"].mean()
    daily["soil"] = daily["date"].map(soil_daily)
    daily["level"] = [classify(r, s) for r, s in zip(daily["rain_mm"], daily["soil"])]

    today = pd.Timestamp.now(tz="Africa/Lagos").normalize().tz_localize(None)
    return {
        "past": daily[daily["date"] < today].reset_index(drop=True),
        "future": daily[daily["date"] >= today].reset_index(drop=True),
        "elevation_m": js.get("elevation"),
        "fetched_at": datetime.now(),
    }


@st.cache_data(show_spinner=False)
def demo_zones(state: str, lat: float, lon: float):
    """DEMO risk zones. Fixed per state so they don't change on every click."""
    rng = np.random.default_rng(stable_seed(f"zones-{state}"))
    n = 10
    return pd.DataFrame({
        "Zone": [f"Zone {i + 1}" for i in range(n)],
        "Latitude": lat + rng.uniform(-0.4, 0.4, n),
        "Longitude": lon + rng.uniform(-0.4, 0.4, n),
        "Risk Level": rng.choice(RISK_ORDER, n),
        "Population": rng.integers(1000, 50000, n),
    })


# -----------------------------------------------------------------------------
# SMS dispatch
# -----------------------------------------------------------------------------
def send_sms(recipients: list, message: str):
    username = os.getenv("AT_USERNAME", "sandbox")
    api_key = os.getenv("AT_API_KEY")
    if not api_key:
        return False, "AT_API_KEY is not set in Space Secrets."
    try:
        import africastalking
        africastalking.initialize(username, api_key)
        kwargs = {}
        if os.getenv("AT_SENDER_ID"):
            kwargs["sender_id"] = os.getenv("AT_SENDER_ID")
        return True, africastalking.SMS.send(message, recipients, **kwargs)
    except Exception as e:  # report any provider error to the operator
        return False, str(e)


def dispatcher_unlocked() -> bool:
    password = os.getenv("DISPATCH_PASSWORD")
    if not password:
        st.info("SMS dispatch is switched off. Set DISPATCH_PASSWORD in Space Secrets to enable it.")
        return False
    if st.session_state.get("dispatch_ok"):
        return True
    entered = st.text_input("Operator password", type="password")
    if st.button("Unlock dispatch"):
        if hmac.compare_digest(entered.encode(), password.encode()):
            st.session_state.dispatch_ok = True
            st.rerun()
        else:
            st.error("Wrong password.")
    return False


# -----------------------------------------------------------------------------
# Views
# -----------------------------------------------------------------------------
def weather_unavailable():
    st.warning("Live weather data is unavailable right now. No figures are shown rather than guessed ones. Try again in a few minutes.")


def show_overview(loc, wx):
    st.subheader(f"📊 Rainfall in {loc['place']}, {loc['state']}")
    if wx is None:
        weather_unavailable()
        return
    both = pd.concat([wx["past"].assign(kind="Observed (past 7 days)"),
                      wx["future"].assign(kind="Forecast (next 7 days)")])
    fig = px.bar(both, x="date", y="rain_mm", color="kind",
                 color_discrete_map={"Observed (past 7 days)": "#90A4AE",
                                     "Forecast (next 7 days)": "#1565C0"},
                 labels={"date": "Date", "rain_mm": "Rainfall (mm)", "kind": ""})
    fig.add_hline(y=RAIN_MEDIUM_MM, line_dash="dot", line_color=RISK_COLORS["Medium"],
                  annotation_text="Medium threshold")
    fig.add_hline(y=RAIN_HIGH_MM, line_dash="dot", line_color=RISK_COLORS["High"],
                  annotation_text="High threshold")
    fig.update_layout(height=400, margin=dict(t=30, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    st.caption("Source: Open-Meteo forecast API (national weather service models). "
               f"Fetched {wx['fetched_at']:%d %b %Y, %H:%M}.")

    st.divider()
    st.subheader("📈 Historical flood events")
    st.info("Not loaded yet. Add verified NEMA / NIHSA flood records for this state "
            "(year, LGAs affected, people affected) to show them here.")


def show_risk_map(loc):
    st.subheader(f"🗺️ Risk zones around {loc['place']}")
    st.warning("Demo data: these zones are placeholders to show how the map will work. "
               "They are not real risk assessments.", icon="🧪")
    zones = demo_zones(loc["state"], loc["lat"], loc["lon"])

    scatter_fn = getattr(px, "scatter_map", None) or px.scatter_mapbox
    style_key = "map_style" if hasattr(px, "scatter_map") else "mapbox_style"
    fig = scatter_fn(
        zones, lat="Latitude", lon="Longitude", color="Risk Level", size="Population",
        hover_name="Zone", hover_data={"Population": True, "Latitude": False, "Longitude": False},
        color_discrete_map=RISK_COLORS, category_orders={"Risk Level": RISK_ORDER},
        zoom=8, height=500, center={"lat": loc["lat"], "lon": loc["lon"]},
        **{style_key: "open-street-map"},
    )
    fig.update_layout(margin=dict(r=0, t=10, l=0, b=0))
    st.plotly_chart(fig, width="stretch")

    counts = zones["Risk Level"].value_counts().reindex(RISK_ORDER, fill_value=0)
    c1, c2 = st.columns([1, 2])
    with c1:
        pie = px.pie(values=counts.values, names=counts.index, color=counts.index,
                     color_discrete_map=RISK_COLORS, title="Zones by risk level (demo)")
        pie.update_layout(height=300, margin=dict(t=40, b=10))
        st.plotly_chart(pie, width="stretch")
    with c2:
        only_high = st.checkbox("Show high-risk zones only")
        table = zones[zones["Risk Level"] == "High"] if only_high else zones
        st.dataframe(
            table[["Zone", "Risk Level", "Population"]].sort_values(
                "Risk Level", key=lambda s: s.map({"High": 0, "Medium": 1, "Low": 2})),
            width="stretch", hide_index=True,
        )


def show_forecast(loc, wx):
    st.subheader(f"📈 7-day outlook for {loc['place']}")
    if wx is None:
        weather_unavailable()
        return
    fut = wx["future"]
    fig = go.Figure(go.Bar(
        x=fut["date"], y=fut["rain_mm"],
        marker_color=[RISK_COLORS.get(l, "#9E9E9E") for l in fut["level"]],
        text=fut["level"], textposition="outside",
    ))
    fig.update_layout(height=380, margin=dict(t=30, b=10),
                      xaxis_title="Date", yaxis_title="Forecast rainfall (mm)")
    st.plotly_chart(fig, width="stretch")

    table = fut.assign(
        Date=fut["date"].dt.strftime("%a %d %b"),
        **{"Rain (mm)": fut["rain_mm"].round(1),
           "Topsoil moisture (m³/m³)": fut["soil"].round(2),
           "Indicator": fut["level"]},
    )[["Date", "Rain (mm)", "Topsoil moisture (m³/m³)", "Indicator"]]
    st.dataframe(table, width="stretch", hide_index=True)

    st.divider()
    st.subheader("🤖 How the indicator works")
    st.markdown(
        f"- **Low** below {RAIN_MEDIUM_MM:.0f} mm, **Medium** from {RAIN_MEDIUM_MM:.0f} mm, "
        f"**High** from {RAIN_HIGH_MM:.0f} mm of rain in a day.\n"
        f"- If topsoil moisture is {SOIL_SATURATED} m³/m³ or more, the level goes up one step, "
        "because wet ground absorbs less rain.\n"
        "- This is a rule, not a trained model. It does not yet account for river levels, "
        "dam releases or upstream rainfall. A machine-learning model trained on NIHSA flood "
        "records is the next stage; its accuracy will be shown here once it has been tested."
    )


def show_alerts(loc, wx, level_today):
    st.subheader("📲 Emergency SMS dispatch")
    if wx is not None:
        rain_today = wx["future"]["rain_mm"].iloc[0]
        msg = f"Today's indicator for {loc['place']}: **{level_today}** ({rain_today:.1f} mm forecast)."
        {"High": st.error, "Medium": st.warning}.get(level_today, st.info)(msg)

    if not dispatcher_unlocked():
        return

    templates = {
        "High": "FLOOD WARNING: Heavy rain expected in {place}, {state} today. "
                "Move to higher ground and avoid rivers and drains.",
        "Medium": "FLOOD WATCH: Heavy rain possible in {place}, {state}. "
                  "Keep drains clear and be ready to move.",
        "Low": "FLOOD ADVISORY: No major flood risk in {place}, {state} today. Stay alert.",
    }
    default = templates.get(level_today, templates["Low"]).format(**loc) + " - Flood EWS Pilot"

    numbers_raw = st.text_area("Recipient phone numbers (comma or new line separated)",
                               placeholder="0803 000 0000, 0806 000 0000")
    message = st.text_area("Message", value=default[:SMS_MAX_CHARS], max_chars=SMS_MAX_CHARS)

    parsed = [n for n in re.split(r"[,\n]", numbers_raw) if n.strip()]
    valid = [v for v in (normalise_ng_number(n) for n in parsed) if v]
    invalid = [n.strip() for n in parsed if not normalise_ng_number(n)]
    valid = list(dict.fromkeys(valid))  # remove duplicates, keep order

    if invalid:
        st.warning("Not valid Nigerian mobile numbers: " + ", ".join(invalid))
    st.caption(f"{len(valid)} valid recipient(s) · {len(message)}/{SMS_MAX_CHARS} characters")

    wait = SMS_COOLDOWN_SECONDS - (time.time() - st.session_state.get("last_send", 0))
    blocked = not valid or not message.strip() or len(valid) > SMS_MAX_RECIPIENTS or wait > 0
    if len(valid) > SMS_MAX_RECIPIENTS:
        st.error(f"Maximum {SMS_MAX_RECIPIENTS} recipients per send.")
    if wait > 0:
        st.caption(f"Next send possible in {int(wait)} seconds.")

    confirm = st.checkbox(f"I confirm this message should go to {len(valid)} recipient(s).")
    if st.button("Send SMS", type="primary", disabled=blocked or not confirm, width="stretch"):
        with st.spinner("Sending…"):
            ok, details = send_sms(valid, message.strip())
        st.session_state.last_send = time.time()
        if ok:
            st.success(f"Sent to {len(valid)} recipient(s).")
            with st.expander("Provider response"):
                st.json(details)
        else:
            st.error(f"Sending failed: {details}")


def show_project_status():
    st.subheader("🏛️ Project status")
    st.markdown("**Intended partner agencies** (data and dissemination partnerships to be formalised)")
    st.markdown(
        "- NEMA (National Emergency Management Agency)\n"
        "- NiMet (Nigerian Meteorological Agency)\n"
        "- NIHSA (Nigeria Hydrological Services Agency)\n"
        "- NIPOST (postcode directory)\n"
        "- NASRDA (satellite data)"
    )
    st.divider()
    st.markdown("**Component status**")
    status = pd.DataFrame([
        ("Rainfall and soil moisture feed", "Live", "Open-Meteo, any location in Nigeria"),
        ("State selection", "Live", "All 36 states + FCT, at the state capital"),
        ("Postcode lookup", "Partial", f"{len(POSTCODE_PREFIXES)} postcode prefixes so far"),
        ("Risk indicator", "Live (rule-based)", "Pilot thresholds, to be calibrated"),
        ("Risk zone map", "Demo", "Needs real flood-extent / elevation data"),
        ("Machine-learning model", "Planned", "Training on NIHSA historical records"),
        ("SMS dispatch", "Pilot", "Password-protected, Africa's Talking"),
        ("Local-language alerts", "Planned", "Hausa, Yoruba, Igbo, Pidgin; native-speaker review"),
    ], columns=["Component", "Status", "Notes"])
    st.dataframe(status, width="stretch", hide_index=True)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # ---- Sidebar: one location, chosen by postcode OR state ----------------
    st.sidebar.title("🇳🇬 Flood Early Warning")
    postcode = st.sidebar.text_input("NIPOST postcode (optional)", max_chars=6,
                                     placeholder="e.g. 820001")
    loc = resolve_postcode(postcode) if postcode.strip() else None

    if postcode.strip() and loc is None:
        st.sidebar.warning("Postcode not recognised yet. Choose a state below instead.")

    if loc:
        st.sidebar.success(f"📍 {loc['place']}, {loc['state']}")
    else:
        state = st.sidebar.selectbox("State", STATES, index=STATES.index("FCT"))
        loc = location_for_state(state)
        st.sidebar.caption(f"Showing the state capital, {loc['place']}.")

    if st.sidebar.button("🔄 Refresh weather", width="stretch"):
        fetch_weather.clear()
        st.toast("Weather data refreshed", icon="🔄")

    with st.spinner("Fetching weather data…"):
        wx = fetch_weather(loc["lat"], loc["lon"])

    # ---- Header -----------------------------------------------------------
    st.markdown('<div class="main-header">🌊 Nigerian National Flood Prediction System</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="sub-header">Pilot early-warning dashboard for '
                f'<strong>{loc["place"]}, {loc["state"]}</strong></div>', unsafe_allow_html=True)

    # ---- Top metrics ------------------------------------------------------
    if wx is not None:
        today = wx["future"].iloc[0]
        level_today = today["level"]
        week_max = wx["future"]["rain_mm"].max()
        soil_txt = f"{today['soil']:.2f} m³/m³" if pd.notna(today["soil"]) else "n/a"
        elev_txt = f"{wx['elevation_m']:.0f} m" if wx["elevation_m"] is not None else "n/a"
    else:
        level_today, soil_txt, elev_txt = "Unknown", "n/a", "n/a"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🌧️ Rain today (forecast)", f"{today['rain_mm']:.1f} mm" if wx else "n/a")
    c2.metric("📅 Wettest day this week", f"{week_max:.1f} mm" if wx else "n/a")
    c3.metric("💧 Topsoil moisture", soil_txt)
    c4.metric("⛰️ Elevation", elev_txt)

    if level_today == "High":
        st.error(f"High flood risk indicator for {loc['place']} today.", icon="🚨")
    elif level_today == "Medium":
        st.warning(f"Medium flood risk indicator for {loc['place']} today.", icon="⚠️")
    elif level_today == "Low":
        st.success(f"Low flood risk indicator for {loc['place']} today.", icon="✅")

    if on_watch_list(loc["state"], loc["place"]):
        st.info(f"{loc['place']} is on the project watch list of LGAs with past flooding. "
                "Check the current NIHSA Annual Flood Outlook for the official rating.")

    # ---- Tabs ---------------------------------------------------------------
    t1, t2, t3, t4, t5 = st.tabs(["📊 Rainfall", "🗺️ Risk map", "📈 7-day outlook",
                                  "📲 Alerts", "🏛️ Project status"])
    with t1:
        show_overview(loc, wx)
    with t2:
        show_risk_map(loc)
    with t3:
        show_forecast(loc, wx)
    with t4:
        show_alerts(loc, wx, level_today)
    with t5:
        show_project_status()

    st.divider()
    st.caption("Pilot system for research and demonstration. Not an official warning service. "
               "For official flood warnings follow NEMA, NiMet and NIHSA.")


if __name__ == "__main__":
    main()
