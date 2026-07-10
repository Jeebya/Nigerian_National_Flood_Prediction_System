from datetime import datetime, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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

# Design tokens: colors keyed to risk level are defined once and reused
# everywhere (banner, metric deltas, map, pie charts) so a "High" risk always
# means the same red across every chart on the page.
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
# Cached / stable data
# -----------------------------------------------------------------------------
@st.cache_data
def get_historical_data():
    return pd.DataFrame(
        {
            "Year": [2019, 2020, 2021, 2022, 2023],
            "Flood Events": [3, 5, 2, 4, 6],
            "Affected Population": [15000, 25000, 8000, 18000, 30000],
        }
    )


@st.cache_data
def get_state_coordinates():
    return {
        "Lagos": [6.5244, 3.3792],
        "Kaduna": [10.5105, 7.4165],
        "Kano": [12.0022, 8.5920],
        "Rivers": [4.8156, 6.9478],
        "Default": [9.0765, 8.6753],
    }


@st.cache_data
def get_environmental_series(state: str, seed_offset: int):
    """Cached 7-day rainfall history + 7-day forecast, keyed to state so it
    doesn't regenerate (and visually jump) on every unrelated interaction."""
    import random

    rng = random.Random(f"env-{state}-{seed_offset}")
    past_dates = [datetime.now() - timedelta(days=i) for i in range(7, 0, -1)]
    past_rainfall = [rng.uniform(0, 50) for _ in range(7)]

    future_dates = [datetime.now() + timedelta(days=i) for i in range(7)]
    probabilities = [rng.uniform(10, 80) for _ in range(7)]
    rainfall_forecast = [rng.uniform(0, 30) for _ in range(7)]

    return {
        "past_dates": past_dates,
        "past_rainfall": past_rainfall,
        "future_dates": future_dates,
        "probabilities": probabilities,
        "rainfall_forecast": rainfall_forecast,
    }


@st.cache_data
def get_risk_zones(state: str, seed_offset: int):
    import random

    rng = random.Random(f"zones-{state}-{seed_offset}")
    coordinates = get_state_coordinates()
    center = coordinates.get(state, coordinates["Default"])

    zones = pd.DataFrame(
        {
            "Zone": [f"Zone {i + 1}" for i in range(10)],
            "Latitude": [center[0] + rng.uniform(-0.5, 0.5) for _ in range(10)],
            "Longitude": [center[1] + rng.uniform(-0.5, 0.5) for _ in range(10)],
            "Risk Level": [rng.choice(RISK_ORDER) for _ in range(10)],
            "Population": [rng.randint(1000, 50000) for _ in range(10)],
        }
    )
    return zones, center


@st.cache_data
def get_deployment_status(seed_offset: int):
    import random

    rng = random.Random(f"deploy-{seed_offset}")
    states = get_nigerian_states()
    rows = []
    for state in states:
        status = rng.choice(["Deployed", "In Progress", "Planned"])
        coverage = rng.randint(60, 100) if status == "Deployed" else rng.randint(20, 60)
        rows.append(
            {
                "State": state,
                "Status": status,
                "Coverage (%)": coverage,
                "Last Update": datetime.now().strftime("%Y-%m-%d"),
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------
def risk_banner(state: str, data: dict):
    """Uses Streamlit's native alert components (st.error/warning/success)
    instead of raw HTML divs. This fixes an accessibility/contrast issue in
    the original (colors didn't adapt to dark mode) and reads correctly with
    screen readers, while keeping the same red/orange/green semantics."""
    level = data["risk_level"]
    message = (
        f"**{level} flood risk in {state}** — probability "
        f"{data['risk_probability']:.1f}% · updated "
        f"{data['last_updated'].strftime('%H:%M:%S')}"
    )
    if level == "High":
        st.error(f"🚨 {message}", icon="🚨")
    elif level == "Medium":
        st.warning(f"⚠️ {message}", icon="⚠️")
    else:
        st.success(f"✅ {message}", icon="✅")


# -----------------------------------------------------------------------------
# App Sections (Views)
# -----------------------------------------------------------------------------
def show_dashboard(state, data, seed_offset):
    st.subheader(f"📊 {state} Flood Risk Dashboard")

    env = get_environmental_series(state, seed_offset)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.line(
            x=env["past_dates"],
            y=env["past_rainfall"],
            title="7-Day Rainfall Pattern",
            labels={"x": "Date", "y": "Rainfall (mm)"},
        )
        fig.update_traces(line_color="#1f77b4")
        fig.update_layout(margin=dict(t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        risk_data = {"Risk Level": RISK_ORDER, "Areas": [60, 25, 15]}
        fig = px.pie(
            values=risk_data["Areas"],
            names=risk_data["Risk Level"],
            title="Risk Distribution Across Areas",
            color=risk_data["Risk Level"],
            color_discrete_map=RISK_COLORS,
            category_orders={"names": RISK_ORDER},
        )
        fig.update_layout(margin=dict(t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("📈 Historical Flood Events")
    historical_df = get_historical_data()

    hist_col1, hist_col2 = st.columns([2, 1])
    with hist_col1:
        fig_hist = px.bar(
            historical_df,
            x="Year",
            y="Flood Events",
            title="Flood Events by Year",
            text="Flood Events",
        )
        fig_hist.update_traces(marker_color="#1f77b4")
        fig_hist.update_layout(margin=dict(t=50, b=10))
        st.plotly_chart(fig_hist, use_container_width=True)
    with hist_col2:
        st.dataframe(historical_df, use_container_width=True, hide_index=True)


def show_risk_maps(state, data, seed_offset):
    st.subheader(f"🗺️ {state} Flood Risk Mapping")

    zones_data, center = get_risk_zones(state, seed_offset)

    legend_cols = st.columns(3)
    for col, level in zip(legend_cols, RISK_ORDER):
        col.markdown(
            f"<span style='color:{RISK_COLORS[level]}'>●</span> **{level} risk**",
            unsafe_allow_html=True,
        )

    with st.spinner("Loading risk zones…"):
        fig = px.scatter_mapbox(
            zones_data,
            lat="Latitude",
            lon="Longitude",
            color="Risk Level",
            size="Population",
            hover_name="Zone",
            hover_data={"Population": True, "Latitude": False, "Longitude": False},
            color_discrete_map=RISK_COLORS,
            category_orders={"Risk Level": RISK_ORDER},
            zoom=8,
            height=520,
            title=f"{state} Flood Risk Zones",
        )
        fig.update_layout(
            mapbox_style="open-street-map",
            mapbox=dict(center=dict(lat=center[0], lon=center[1])),
            margin={"r": 0, "t": 40, "l": 0, "b": 0},
            legend_title_text="Risk Level",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("📋 Risk Zones Details")
    only_high = st.checkbox("Show high-risk zones only", value=False)
    table = zones_data if not only_high else zones_data[zones_data["Risk Level"] == "High"]
    st.dataframe(
        table[["Zone", "Risk Level", "Population"]].sort_values(
            "Risk Level", key=lambda s: s.map({"High": 0, "Medium": 1, "Low": 2})
        ),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Population": st.column_config.NumberColumn(format="%d"),
        },
    )


def show_alerts(state, data, seed_offset):
    st.subheader(f"📱 {state} Alert System")

    import random

    rng = random.Random(f"alerts-{state}-{seed_offset}")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**🚨 Active Alerts**")
        if data["active_alerts"] > 0:
            for i in range(data["active_alerts"]):
                alert_type = rng.choice(["High Water Level", "Heavy Rainfall", "Dam Release"])
                location = f"LGA {i + 1}"
                st.warning(f"⚠️ {alert_type} — {location}", icon="⚠️")
        else:
            st.success("✅ No active alerts for this state", icon="✅")

    with col2:
        st.markdown("**📞 Communication Channel Reach**")
        channels = {
            "📱 SMS": 0.67,
            "📲 WhatsApp": 0.89,
            "📧 Email": 0.45,
            "📻 Radio": 0.78,
        }
        for name, rate in channels.items():
            st.progress(rate, text=f"{name} — {rate:.0%} delivery")

    st.divider()
    st.subheader("📋 Alert Templates")
    templates = {
        "High Risk": "🚨 URGENT: High flood risk detected in your area. Move to higher ground immediately. Follow evacuation routes. Stay tuned for updates.",
        "Medium Risk": "⚠️ WARNING: Moderate flood risk in your area. Prepare emergency supplies. Avoid low-lying areas. Monitor updates.",
        "Low Risk": "ℹ️ ADVISORY: Low flood risk detected. Stay alert and prepared. Normal activities can continue with caution.",
    }

    for risk_level, template in templates.items():
        with st.expander(f"{risk_level} Alert Template", expanded=(risk_level == data["risk_level"] + " Risk")):
            st.code(template, language=None)
            btn_col1, btn_col2, btn_col3 = st.columns(3)
            with btn_col1:
                st.button("📱 Send SMS", key=f"sms_{risk_level}", use_container_width=True)
            with btn_col2:
                st.button("📲 Send WhatsApp", key=f"whatsapp_{risk_level}", use_container_width=True)
            with btn_col3:
                st.button("📧 Send Email", key=f"email_{risk_level}", use_container_width=True)


def show_predictions(state, data, seed_offset):
    st.subheader(f"📈 {state} Flood Predictions")

    env = get_environmental_series(state, seed_offset)

    col1, col2 = st.columns(2)

    with col1:
        fig_prob = go.Figure()
        fig_prob.add_trace(
            go.Scatter(
                x=env["future_dates"],
                y=env["probabilities"],
                mode="lines+markers",
                name="Flood Probability (%)",
                line=dict(color=RISK_COLORS["High"], width=3),
                fill="tozeroy",
                fillcolor="rgba(198,40,40,0.08)",
            )
        )
        fig_prob.update_layout(
            title="7-Day Flood Probability Forecast",
            xaxis_title="Date",
            yaxis_title="Probability (%)",
            height=380,
            margin=dict(t=50, b=10),
        )
        st.plotly_chart(fig_prob, use_container_width=True)

    with col2:
        fig_rain = go.Figure()
        fig_rain.add_trace(
            go.Bar(
                x=env["future_dates"],
                y=env["rainfall_forecast"],
                name="Predicted Rainfall (mm)",
                marker_color="#1f77b4",
            )
        )
        fig_rain.update_layout(
            title="7-Day Rainfall Forecast",
            xaxis_title="Date",
            yaxis_title="Rainfall (mm)",
            height=380,
            margin=dict(t=50, b=10),
        )
        st.plotly_chart(fig_rain, use_container_width=True)

    st.divider()
    st.subheader("🤖 Prediction Model Information")

    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.metric("Model Accuracy", "87.3%", "+2.1%", help="7-day rolling backtest accuracy")
    with m_col2:
        st.metric("Data Sources", "15", "+3", help="Satellite, ground sensor, and agency feeds")
    with m_col3:
        st.metric("Last Update", "2 hours ago", help="Time since the model last ingested new data")

    with st.expander("Model features used", expanded=False):
        st.markdown(
            """
            * Rainfall patterns and intensity
            * NDVI vegetation indices
            * Topographical risk factors
            * Historical flood data
            * Soil moisture levels
            * River water levels
            """
        )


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
            "Average Response Time": "15 minutes",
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
    with filter_cols[1]:
        st.download_button(
            "⬇️ Download CSV",
            deployment_df.to_csv(index=False).encode("utf-8"),
            file_name="deployment_status.csv",
            mime="text/csv",
            use_container_width=True,
        )

    filtered_df = deployment_df[deployment_df["Status"].isin(status_filter)]
    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Coverage (%)": st.column_config.ProgressColumn(
                "Coverage (%)", min_value=0, max_value=100, format="%d%%"
            ),
        },
    )

    status_counts = deployment_df["Status"].value_counts()
    fig = px.pie(
        values=status_counts.values,
        names=status_counts.index,
        title="National Deployment Status Distribution",
        color=status_counts.index,
        color_discrete_map={"Deployed": "#2E7D32", "In Progress": "#E65100", "Planned": "#9E9E9E"},
    )
    fig.update_layout(margin=dict(t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)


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
        get_environmental_series.clear()
        get_risk_zones.clear()
        get_deployment_status.clear()
        st.toast("Data refreshed", icon="🔄")

    data = generate_sample_data(selected_state)
    data.setdefault("last_updated", datetime.now())
    st.sidebar.caption(f"Last updated: {data['last_updated'].strftime('%Y-%m-%d %H:%M:%S')}")

    with st.sidebar.expander("ℹ️ Risk level key"):
        for level in RISK_ORDER:
            st.markdown(
                f"<span style='color:{RISK_COLORS[level]}'>●</span> **{level}**",
                unsafe_allow_html=True,
            )

    # ---- Header --------------------------------------------------------
    st.markdown('<div class="main-header">🌊 Nigerian National Flood Prediction System</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="sub-header">Real-time monitoring and forecasting · currently viewing '
        f'<strong>{selected_state}</strong></div>',
        unsafe_allow_html=True,
    )

    # ---- Top metrics -----------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🌧️ Rainfall (24h)", f"{data['rainfall']:.1f}mm", f"{data['rainfall_change']:+.1f}mm")
    with col2:
        st.metric("🌿 NDVI Index", f"{data['ndvi']:.2f}", f"{data['ndvi_change']:+.2f}")
    with col3:
        st.metric(
            "📊 Flood Risk",
            data["risk_level"],
            f"{data['risk_probability']:.1f}%",
            delta_color="inverse",
        )
    with col4:
        st.metric("🚨 Active Alerts", str(data["active_alerts"]))

    risk_banner(selected_state, data)
    st.write("")

    # ---- Tabs --------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📊 Dashboard", "🗺️ Risk Maps", "📱 Alerts", "📈 Predictions", "🏛️ Federal"]
    )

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
    st.caption(
        "Nigerian National Flood Prediction System · demo data for illustration only · "
        f"session refresh #{st.session_state.seed_offset}"
    )


if __name__ == "__main__":
    main()