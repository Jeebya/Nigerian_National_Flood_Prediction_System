import hashlib
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Assumed custom module imports
from sample_data import generate_sample_data, get_nigerian_states

# -----------------------------------------------------------------------------
# Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Nigerian National Flood Prediction System",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

RISK_COLORS = {"Low": "#2E7D32", "Medium": "#E65100", "High": "#C62828"}
RISK_BG = {"Low": "#E8F5E9", "Medium": "#FFF3E0", "High": "#FDECEA"}
RISK_ORDER = ["Low", "Medium", "High"]

CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        margin-bottom: 0.1rem;
    }
    .sub-header {
        color: var(--text-color-secondary, #6b7280);
        font-size: 0.95rem;
        margin-bottom: 1.4rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(127, 127, 127, 0.06);
        border-radius: 10px;
        padding: 0.9rem 1rem;
    }
    div[data-testid="stMetricLabel"] {
        font-weight: 600;
    }
    .state-caption {
        font-size: 0.85rem;
        color: var(--text-color-secondary, #6b7280);
    }
    footer {visibility: hidden;}
</style>
"""

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def get_stable_seed(seed_str: str) -> int:
    """Generate a stable integer seed for NumPy from a string."""
    return int(hashlib.md5(seed_str.encode()).hexdigest(), 16) % (2**32)

def risk_banner(state: str, data: dict):
    """Renders a native Streamlit alert banner based on risk level."""
    level = data.get("risk_level", "Low")
    prob = data.get("risk_probability", 0.0)
    updated = data.get("last_updated", datetime.now()).strftime('%H:%M:%S')
    
    message = f"**{level} flood risk in {state}** — probability {prob:.1f}% · updated {updated}"
    
    if level == "High":
        st.error(f"🚨 {message}", icon="🚨")
    elif level == "Medium":
        st.warning(f"⚠️ {message}", icon="⚠️")
    else:
        st.success(f"✅ {message}", icon="✅")

# -----------------------------------------------------------------------------
# Cached Data Loaders
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_historical_data():
    return pd.DataFrame({
        "Year": [2019, 2020, 2021, 2022, 2023],
        "Flood Events": [3, 5, 2, 4, 6],
        "Affected Population": [15000, 25000, 8000, 18000, 30000],
    })

@st.cache_data(show_spinner=False)
def get_state_coordinates():
    return {
        "Lagos": [6.5244, 3.3792],
        "Kaduna": [10.5105, 7.4165],
        "Kano": [12.0022, 8.5920],
        "Rivers": [4.8156, 6.9478],
        "Default": [9.0765, 8.6753],
    }

@st.cache_data(show_spinner=False)
def get_environmental_series(state: str, seed_offset: int):
    rng = np.random.default_rng(get_stable_seed(f"env-{state}-{seed_offset}"))
    now = datetime.now()
    
    return {
        "past_dates": [now - timedelta(days=i) for i in range(7, 0, -1)],
        "past_rainfall": rng.uniform(0, 50, 7),
        "future_dates": [now + timedelta(days=i) for i in range(7)],
        "probabilities": rng.uniform(10, 80, 7),
        "rainfall_forecast": rng.uniform(0, 30, 7),
    }

@st.cache_data(show_spinner=False)
def get_risk_zones(state: str, seed_offset: int):
    rng = np.random.default_rng(get_stable_seed(f"zones-{state}-{seed_offset}"))
    coords = get_state_coordinates()
    center = coords.get(state, coords["Default"])

    n_zones = 10
    zones = pd.DataFrame({
        "Zone": [f"Zone {i + 1}" for i in range(n_zones)],
        "Latitude": center[0] + rng.uniform(-0.5, 0.5, n_zones),
        "Longitude": center[1] + rng.uniform(-0.5, 0.5, n_zones),
        "Risk Level": rng.choice(RISK_ORDER, n_zones),
        "Population": rng.integers(1000, 50000, n_zones),
    })
    return zones, center

@st.cache_data(show_spinner=False)
def get_deployment_status(seed_offset: int):
    rng = np.random.default_rng(get_stable_seed(f"deploy-{seed_offset}"))
    states = get_nigerian_states()
    n_states = len(states)
    
    statuses = rng.choice(["Deployed", "In Progress", "Planned"], n_states)
    coverages = np.where(
        statuses == "Deployed",
        rng.integers(60, 100, n_states),
        rng.integers(20, 60, n_states)
    )
    
    return pd.DataFrame({
        "State": states,
        "Status": statuses,
        "Coverage (%)": coverages,
        "Last Update": datetime.now().strftime("%Y-%m-%d"),
    })

# -----------------------------------------------------------------------------
# App Sections (Views)
# -----------------------------------------------------------------------------
def show_dashboard(state, data, seed_offset):
    st.subheader(f"📊 {state} Flood Risk Dashboard")
    env = get_environmental_series(state, seed_offset)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.line(
            x=env["past_dates"], y=env["past_rainfall"],
            title="7-Day Rainfall Pattern",
            labels={"x": "Date", "y": "Rainfall (mm)"},
        )
        fig.update_traces(line_color="#1f77b4")
        fig.update_layout(margin=dict(t=50, b=10))
        st.plotly_chart(fig, use_container_width=True, theme="streamlit")

    with col2:
        fig = px.pie(
            values=[60, 25, 15],
            names=RISK_ORDER,
            title="Risk Distribution Across Areas",
            color=RISK_ORDER,
            color_discrete_map=RISK_COLORS,
            category_orders={"names": RISK_ORDER},
        )
        fig.update_layout(margin=dict(t=50, b=10))
        st.plotly_chart(fig, use_container_width=True, theme="streamlit")

    st.divider()
    st.subheader("📈 Historical Flood Events")
    historical_df = get_historical_data()

    hist_col1, hist_col2 = st.columns([2, 1])
    with hist_col1:
        fig_hist = px.bar(
            historical_df, x="Year", y="Flood Events",
            title="Flood Events by Year", text="Flood Events",
        )
        fig_hist.update_traces(marker_color="#1f77b4")
        fig_hist.update_layout(margin=dict(t=50, b=10))
        st.plotly_chart(fig_hist, use_container_width=True, theme="streamlit")
        
    with hist_col2:
        st.dataframe(historical_df, use_container_width=True, hide_index=True)


def show_risk_maps(state, data, seed_offset):
    st.subheader(f"🗺️ {state} Flood Risk Mapping")
    zones_data, center = get_risk_zones(state, seed_offset)

    legend_cols = st.columns(3)
    for col, level in zip(legend_cols, RISK_ORDER):
        col.markdown(f"<span style='color:{RISK_COLORS[level]}'>●</span> **{level} risk**", unsafe_allow_html=True)

    with st.spinner("Loading risk zones…"):
        fig = px.scatter_mapbox(
            zones_data, lat="Latitude", lon="Longitude",
            color="Risk Level", size="Population", hover_name="Zone",
            hover_data={"Population": True, "Latitude": False, "Longitude": False},
            color_discrete_map=RISK_COLORS,
            category_orders={"Risk Level": RISK_ORDER},
            zoom=8, height=520, title=f"{state} Flood Risk Zones",
        )
        fig.update_layout(
            mapbox_style="open-street-map",
            mapbox=dict(center=dict(lat=center[0], lon=center[1])),
            margin={"r": 0, "t": 40, "l": 0, "b": 0},
            legend_title_text="Risk Level",
        )
        st.plotly_chart(fig, use_container_width=True, theme="streamlit")

    st.subheader("📋 Risk Zones Details")
    only_high = st.checkbox("Show high-risk zones only", value=False)
    table = zones_data.loc[zones_data["Risk Level"] == "High"] if only_high else zones_data
    
    st.dataframe(
        table[["Zone", "Risk Level", "Population"]].sort_values(
            "Risk Level", key=lambda s: s.map({"High": 0, "Medium": 1, "Low": 2})
        ),
        use_container_width=True, hide_index=True,
        column_config={"Population": st.column_config.NumberColumn(format="%d")},
    )


def show_alerts(state, data, seed_offset):
    st.subheader(f"📱 {state} Alert System")
    rng = np.random.default_rng(get_stable_seed(f"alerts-{state}-{seed_offset}"))

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**🚨 Active Alerts**")
        active_alerts = data.get("active_alerts", 0)
        if active_alerts > 0:
            alert_types = rng.choice(["High Water Level", "Heavy Rainfall", "Dam Release"], active_alerts)
            for i, a_type in enumerate(alert_types):
                st.warning(f"⚠️ {a_type} — LGA {i + 1}", icon="⚠️")
        else:
            st.success("✅ No active alerts for this state", icon="✅")

    with col2:
        st.markdown("**📞 Communication Channel Reach**")
        channels = {"📱 SMS": 0.67, "📲 WhatsApp": 0.89, "📧 Email": 0.45, "📻 Radio": 0.78}
        for name, rate in channels.items():
            st.progress(rate, text=f"{name} — {rate:.0%} delivery")

    st.divider()
    st.subheader("📋 Alert Templates")
    templates = {
        "High Risk": "🚨 URGENT: High flood risk detected in your area. Move to higher ground immediately. Follow evacuation routes. Stay tuned for updates.",
        "Medium Risk": "⚠️ WARNING: Moderate flood risk in your area. Prepare emergency supplies. Avoid low-lying areas. Monitor updates.",
        "Low Risk": "ℹ️ ADVISORY: Low flood risk detected. Stay alert and prepared. Normal activities can continue with caution.",
    }

    current_risk = data.get("risk_level", "Low") + " Risk"
    for risk_level, template in templates.items():
        with st.expander(f"{risk_level} Alert Template", expanded=(risk_level == current_risk)):
            st.code(template, language=None)
            btn_col1, btn_col2, btn_col3 = st.columns(3)
            btn_col1.button("📱 Send SMS", key=f"sms_{risk_level}", use_container_width=True)
            btn_col2.button("📲 Send WhatsApp", key=f"whatsapp_{risk_level}", use_container_width=True)
            btn_col3.button("📧 Send Email", key=f"email_{risk_level}", use_container_width=True)


def show_predictions(state, data, seed_offset):
    st.subheader(f"📈 {state} Flood Predictions")
    env = get_environmental_series(state, seed_offset)

    col1, col2 = st.columns(2)
    with col1:
        fig_prob = go.Figure(go.Scatter(
            x=env["future_dates"], y=env["probabilities"],
            mode="lines+markers", name="Flood Probability (%)",
            line=dict(color=RISK_COLORS["High"], width=3),
            fill="tozeroy", fillcolor="rgba(198,40,40,0.08)",
        ))
        fig_prob.update_layout(
            title="7-Day Flood Probability Forecast",
            xaxis_title="Date", yaxis_title="Probability (%)",
            height=380, margin=dict(t=50, b=10),
        )
        st.plotly_chart(fig_prob, use_container_width=True, theme="streamlit")

    with col2:
        fig_rain = go.Figure(go.Bar(
            x=env["future_dates"], y=env["rainfall_forecast"],
            name="Predicted Rainfall (mm)", marker_color="#1f77b4",
        ))
        fig_rain.update_layout(
            title="7-Day Rainfall Forecast",
            xaxis_title="Date", yaxis_title="Rainfall (mm)",
            height=380, margin=dict(t=50, b=10),
        )
        st.plotly_chart(fig_rain, use_container_width=True, theme="streamlit")

    st.divider()
    st.subheader("🤖 Prediction Model Information")

    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("Model Accuracy", "87.3%", "+2.1%", help="7-day rolling backtest accuracy")
    m_col2.metric("Data Sources", "15", "+3", help="Satellite, ground sensor, and agency feeds")
    m_col3.metric("Last Update", "2 hours ago", help="Time since the model last ingested new data")

    with st.expander("Model features used", expanded=False):
        st.markdown("""
        * Rainfall patterns and intensity
        * NDVI vegetation indices
        * Topographical risk factors
        * Historical flood data
        * Soil moisture levels
        * River water levels
        """)


def show_federal_coordination(seed_offset):
    st.subheader("🏛️ Federal Coordination Framework")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**🏢 Participating Agencies**")
        agencies = [
            "🚨 NEMA (National Emergency Management Agency)",
            "🌦️ NiMet (Nigerian Meteorological Agency)",
            "🛰️ NASRDA (National Space Research Centre)",
            "💧 Federal Ministry of Water Resources",
            "🏛️ Federal Ministry of Environment",
            "📡 NIGCOMSAT (Nigerian Communications Satellite)",
        ]
        for agency in agencies:
            st.markdown(f"✅ {agency}")

    with col2:
        st.markdown("**📊 National Statistics**")
        national_stats = {
            "States Covered": "36 + FCT",
            "Population Protected": "200M+",
            "Active Monitoring Stations": "450+",
            "Data Sources": "25+",
            "Avg Response Time": "15 mins",
            "System Uptime": "99.7%",
        }
        stat_cols = st.columns(2)
        for i, (stat, value) in enumerate(national_stats.items()):
            stat_cols[i % 2].metric(stat, value)

    st.divider()
    st.subheader("🗺️ National Deployment Status")

    deployment_df = get_deployment_status(seed_offset)

    filter_cols = st.columns([2, 1])
    with filter_cols[0]:
        status_filter = st.multiselect(
            "Filter by status",
            options=["Deployed", "In Progress", "Planned"],
            default=["Deployed", "In Progress", "Planned"],
        )
    
    filtered_df = deployment_df.loc[deployment_df["Status"].isin(status_filter)]
    
    with filter_cols[1]:
        st.download_button(
            "⬇️ Download CSV",
            filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="deployment_status.csv", mime="text/csv",
            use_container_width=True,
        )

    st.dataframe(
        filtered_df, use_container_width=True, hide_index=True,
        column_config={
            "Coverage (%)": st.column_config.ProgressColumn(
                "Coverage (%)", min_value=0, max_value=100, format="%d%%"
            ),
        },
    )

    status_counts = deployment_df["Status"].value_counts()
    fig = px.pie(
        values=status_counts.values, names=status_counts.index,
        title="National Deployment Status Distribution",
        color=status_counts.index,
        color_discrete_map={"Deployed": "#2E7D32", "In Progress": "#E65100", "Planned": "#9E9E9E"},
    )
    fig.update_layout(margin=dict(t=50, b=10))
    st.plotly_chart(fig, use_container_width=True, theme="streamlit")


# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if "seed_offset" not in st.session_state:
        st.session_state.seed_offset = 0

    # ---- Sidebar -----------------------------------------------------------
    st.sidebar.image("https://flagcdn.com/w320/ng.png", width=160)
    st.sidebar.title("🇳🇬 Nigeria Flood Prediction")

    states = get_nigerian_states()
    search = st.sidebar.text_input("🔎 Search state", placeholder="e.g. Lagos")
    filtered_states = [s for s in states if search.lower() in s.lower()] if search else states
    
    if not filtered_states:
        st.sidebar.warning("No state matches your search.")
        filtered_states = states

    selected_state = st.sidebar.selectbox("Select State:", filtered_states)

    st.sidebar.divider()
    if st.sidebar.button("🔄 Refresh data", use_container_width=True):
        st.session_state.seed_offset += 1
        st.cache_data.clear()
        st.toast("Data refreshed", icon="🔄")

    data = generate_sample_data(selected_state)
    data.setdefault("last_updated", datetime.now())
    st.sidebar.caption(f"Last updated: {data['last_updated'].strftime('%Y-%m-%d %H:%M:%S')}")

    with st.sidebar.expander("ℹ️ Risk level key"):
        for level in RISK_ORDER:
            st.markdown(f"<span style='color:{RISK_COLORS[level]}'>●</span> **{level}**", unsafe_allow_html=True)

    # ---- Header --------------------------------------------------------
    st.markdown('<div class="main-header">🌊 Nigerian National Flood Prediction System</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="sub-header">Real-time monitoring and forecasting · currently viewing '
        f'<strong>{selected_state}</strong></div>', unsafe_allow_html=True,
    )

    # ---- Top metrics -----------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🌧️ Rainfall (24h)", f"{data.get('rainfall', 0):.1f}mm", f"{data.get('rainfall_change', 0):+.1f}mm")
    col2.metric("🌿 NDVI Index", f"{data.get('ndvi', 0):.2f}", f"{data.get('ndvi_change', 0):+.2f}")
    col3.metric("📊 Flood Risk", data.get("risk_level", "Low"), f"{data.get('risk_probability', 0):.1f}%", delta_color="inverse")
    col4.metric("🚨 Active Alerts", str(data.get("active_alerts", 0)))

    risk_banner(selected_state, data)
    st.write("")

    # ---- Tabs --------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Dashboard", "🗺️ Risk Maps", "📱 Alerts", "📈 Predictions", "🏛️ Federal"])

    with tab1:
        show_dashboard(selected_state, data, st.session_state.seed_offset)
    with tab2:
        show_risk_maps(selected_state, data, st.session_state.seed_offset)
    with tab3:
        show_alerts(selected_state, data, st.session_state.seed_offset)
    with tab4:
        show_predictions(selected_state, data, st.session_state.seed_offset)
    with tab5:
        show_federal_coordination(st.session_state.seed_offset)

    st.divider()
    st.caption(f"Nigerian National Flood Prediction System · demo data for illustration only · session refresh #{st.session_state.seed_offset}")

if __name__ == "__main__":
    main()
    import streamlit as st
from src.nipost_service import NIPOSTAddressService, evaluate_disaster_vulnerability

# Call it anywhere within your dashboard UI sections
service = NIPOSTAddressService()
geo = service.resolve_postcode("820001")
import streamlit as st
from src.nipost_service import NIPOSTAddressService
from src.hydro_met_service import HydroMetService

st.title("🌊 Nigerian National Flood Prediction System (Project Sentinel)")

# 1. Initialize Services
postcode_svc = NIPOSTAddressService()
hydromet_svc = HydroMetService()

# 2. User Input
postcode = st.sidebar.text_input("Enter NIPOST Postcode", value="820001", max_chars=6)
geo = postcode_svc.resolve_postcode(postcode)

st.sidebar.markdown(f"**State:** {geo['state']} | **LGA:** {geo['lga']}")
st.sidebar.markdown(f"**Elevation:** {geo['elevation_m']} m")

# 3. Pull Live Hydro-Met Data
met_data = hydromet_svc.fetch_rainfall_forecast(geo["latitude"], geo["longitude"])
nihsa_data = hydromet_svc.evaluate_nihsa_basin_status(geo["state"], geo["lga"])

# 4. Display Unified Intelligence Metrics
col1, col2, col3 = st.columns(3)
col1.metric("NiMet 24h Rainfall", f"{met_data['rainfall_24h_mm']} mm", delta=met_data['flash_flood_risk'])
col2.metric("Soil Moisture Index", f"{met_data['soil_moisture_index']} m³/m³")
col3.metric("NIHSA Baseline Status", nihsa_data["nihsa_afo_category"])

st.info(f"**Data Telemetry Source:** {met_data['source']} | **NIHSA Advisory:** {nihsa_data['buffer_action']}")
import os
import africastalking
import streamlit as st

def send_flood_sms(phone_numbers: list, message: str):
    """Initializes Africa's Talking and broadcasts an SMS alert."""
    username = os.getenv("AT_USERNAME", "sandbox")
    api_key = os.getenv("AT_API_KEY")

    if not api_key:
        return False, "Missing AT_API_KEY in Space Secrets."

    # Initialize SDK
    africastalking.initialize(username, api_key)
    sms = africastalking.SMS

    # Convert Nigerian numbers (e.g., 080... to +23480...)
    recipients = [
        "+234" + num.strip().lstrip("0") if not num.strip().startswith("+") else num.strip()
        for num in phone_numbers
    ]

    try:
        response = sms.send(message, recipients)
        return True, response
    except Exception as e:
        return False, str(e)
        # NiMet Alert Condition: 24h rainfall >= 65 mm
if rainfall_val >= 65.0:
    st.error(f"🚨 Flash Flood Warning Active! Rainfall: {rainfall_val} mm")

    phone_input = st.text_input("Responder Phone Numbers (comma-separated)", "08037392429, 08067558709")
    
    if st.button("Send Emergency SMS"):
        msg = f"NEMA/NiMet ALERT: Critical flood risk in {geo['lga']}, {geo['state']} ({geo['postcode']}). Rainfall: {rainfall_val}mm. Evacuate low terrain."
        numbers = [n.strip() for n in phone_input.split(",") if n.strip()]
        
        success, details = send_flood_sms(numbers, msg)
        if success:
            st.success("Emergency SMS sent successfully!")
        else:
            st.error(f"Failed to send: {details}")