import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Assuming sample_data.py is in the same directory
from sample_data import generate_sample_data, get_nigerian_states

# -----------------------------------------------------------------------------
# Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Nigerian National Flood Prediction System",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .alert-high {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        padding: 1rem;
        border-radius: 10px;
    }
    .alert-medium {
        background-color: #fff3e0;
        border-left: 5px solid #ff9800;
        padding: 1rem;
        border-radius: 10px;
    }
    .alert-low {
        background-color: #e8f5e8;
        border-left: 5px solid #4caf50;
        padding: 1rem;
        border-radius: 10px;
    }
</style>
"""

# -----------------------------------------------------------------------------
# Cached Data Functions (Optimized for Streamlit)
# -----------------------------------------------------------------------------
@st.cache_data
def get_historical_data():
    """Caches historical flood data so it isn't rebuilt on every re-run."""
    return pd.DataFrame({
        'Year': [2019, 2020, 2021, 2022, 2023],
        'Flood Events': [3, 5, 2, 4, 6],
        'Affected Population': [15000, 25000, 8000, 18000, 30000]
    })

@st.cache_data
def get_state_coordinates():
    """Returns static coordinates for map centers."""
    return {
        'Lagos': [6.5244, 3.3792],
        'Kaduna': [10.5105, 7.4165],
        'Kano': [12.0022, 8.5920],
        'Rivers': [4.8156, 6.9478],
        'Default': [9.0765, 8.6753]  # Center of Nigeria
    }

# -----------------------------------------------------------------------------
# App Sections (Views)
# -----------------------------------------------------------------------------
def show_dashboard(state, data):
    st.subheader(f"📊 {state} Flood Risk Dashboard")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Environmental data chart
        dates = [datetime.now() - timedelta(days=i) for i in range(7, 0, -1)]
        rainfall_data = [random.uniform(0, 50) for _ in range(7)]
        
        fig = px.line(
            x=dates, 
            y=rainfall_data,
            title="7-Day Rainfall Pattern",
            labels={'x': 'Date', 'y': 'Rainfall (mm)'}
        )
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        # Risk levels pie chart
        risk_data = {
            'Risk Level': ['Low', 'Medium', 'High'],
            'Areas': [60, 25, 15]
        }
        fig = px.pie(
            values=risk_data['Areas'], 
            names=risk_data['Risk Level'],
            title="Risk Distribution Across Areas"
        )
        st.plotly_chart(fig, use_container_width=True)
        
    # Historical data
    st.subheader("📈 Historical Flood Events")
    historical_df = get_historical_data()
    st.dataframe(historical_df, use_container_width=True)

def show_risk_maps(state, data):
    st.subheader(f"🗺️ {state} Flood Risk Mapping")
    
    coordinates = get_state_coordinates()
    center = coordinates.get(state, coordinates['Default'])
    
    st.markdown("**Interactive Flood Risk Map**")
    st.info(f"Showing flood risk zones for {state}. Red areas indicate high risk, yellow medium risk, green low risk.")
    
    # Simulated risk zones data
    zones_data = pd.DataFrame({
        'Zone': [f'Zone {i+1}' for i in range(10)],
        'Latitude': [center[0] + random.uniform(-0.5, 0.5) for _ in range(10)],
        'Longitude': [center[1] + random.uniform(-0.5, 0.5) for _ in range(10)],
        'Risk Level': [random.choice(['Low', 'Medium', 'High']) for _ in range(10)],
        'Population': [random.randint(1000, 50000) for _ in range(10)]
    })
    
    # Color mapping for risk levels
    color_map = {'Low': 'green', 'Medium': 'orange', 'High': 'red'}
    zones_data['Color'] = zones_data['Risk Level'].map(color_map)
    
    fig = px.scatter_mapbox(
        zones_data,
        lat='Latitude',
        lon='Longitude',
        color='Risk Level',
        size='Population',
        hover_data=['Zone', 'Population'],
        color_discrete_map=color_map,
        zoom=8,
        height=500,
        title=f"{state} Flood Risk Zones"
    )
    
    fig.update_layout(
        mapbox_style="open-street-map",
        mapbox=dict(center=dict(lat=center[0], lon=center[1])),
        margin={"r":0,"t":40,"l":0,"b":0}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Risk zones table
    st.subheader("📋 Risk Zones Details")
    st.dataframe(zones_data[['Zone', 'Risk Level', 'Population']], use_container_width=True)

def show_alerts(state, data):
    st.subheader(f"📱 {state} Alert System")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**🚨 Active Alerts**")
        if data['active_alerts'] > 0:
            for i in range(data['active_alerts']):
                alert_type = random.choice(['High Water Level', 'Heavy Rainfall', 'Dam Release'])
                location = f"LGA {i+1}"
                st.warning(f"⚠️ {alert_type} - {location}")
        else:
            st.success("✅ No active alerts for this state")
            
    with col2:
        st.markdown("**📞 Communication Channels**")
        st.info("📱 SMS: 67% delivery rate")
        st.info("📲 WhatsApp: 89% delivery rate")
        st.info("📧 Email: 45% delivery rate")
        st.info("📻 Radio: 78% reach")
        
    st.subheader("📋 Alert Templates")
    templates = {
        "High Risk": "🚨 URGENT: High flood risk detected in your area. Move to higher ground immediately. Follow evacuation routes. Stay tuned for updates.",
        "Medium Risk": "⚠️ WARNING: Moderate flood risk in your area. Prepare emergency supplies. Avoid low-lying areas. Monitor updates.",
        "Low Risk": "ℹ️ ADVISORY: Low flood risk detected. Stay alert and prepared. Normal activities can continue with caution."
    }
    
    for risk_level, template in templates.items():
        with st.expander(f"{risk_level} Alert Template"):
            st.write(template)
            btn_col1, btn_col2, btn_col3 = st.columns(3)
            with btn_col1:
                st.button("📱 Send SMS", key=f"sms_{risk_level}")
            with btn_col2:
                st.button("📲 Send WhatsApp", key=f"whatsapp_{risk_level}")
            with btn_col3:
                st.button("📧 Send Email", key=f"email_{risk_level}")

def show_predictions(state, data):
    st.subheader(f"📈 {state} Flood Predictions")
    
    # Generate 7-day prediction data
    dates = [datetime.now() + timedelta(days=i) for i in range(7)]
    probabilities = [random.uniform(10, 80) for _ in range(7)]
    rainfall_forecast = [random.uniform(0, 30) for _ in range(7)]
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_prob = go.Figure()
        fig_prob.add_trace(go.Scatter(
            x=dates, y=probabilities,
            mode='lines+markers',
            name='Flood Probability (%)',
            line=dict(color='red', width=3)
        ))
        fig_prob.update_layout(
            title="7-Day Flood Probability Forecast",
            xaxis_title="Date",
            yaxis_title="Probability (%)",
            height=400
        )
        st.plotly_chart(fig_prob, use_container_width=True)
        
    with col2:
        fig_rain = go.Figure()
        fig_rain.add_trace(go.Bar(
            x=dates, y=rainfall_forecast,
            name='Predicted Rainfall (mm)',
            marker_color='blue'
        ))
        fig_rain.update_layout(
            title="7-Day Rainfall Forecast",
            xaxis_title="Date",
            yaxis_title="Rainfall (mm)",
            height=400
        )
        st.plotly_chart(fig_rain, use_container_width=True)
        
    # Model information
    st.subheader("🤖 Prediction Model Information")
    
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.metric("Model Accuracy", "87.3%", "+2.1%")
    with m_col2:
        st.metric("Data Sources", "15", "+3")
    with m_col3:
        st.metric("Last Update", "2 hours ago", "")
        
    st.markdown("""
    **Model Features:**
    * Rainfall patterns and intensity
    * NDVI vegetation indices
    * Topographical risk factors
    * Historical flood data
    * Soil moisture levels
    * River water levels
    """)

def show_federal_coordination():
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
            "📡 NIGCOMSAT (Nigerian Communications Satellite)"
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
            "System Uptime": "99.7%"
        }
        for stat, value in national_stats.items():
            st.metric(stat, value)
            
    # National deployment status
    st.subheader("🗺️ National Deployment Status")
    
    states = get_nigerian_states()
    deployment_status = []
    for state in states:
        status = random.choice(['Deployed', 'In Progress', 'Planned'])
        coverage = random.randint(60, 100) if status == 'Deployed' else random.randint(20, 60)
        deployment_status.append({
            'State': state,
            'Status': status,
            'Coverage (%)': coverage,
            'Last Update': datetime.now().strftime('%Y-%m-%d')
        })
        
    deployment_df = pd.DataFrame(deployment_status)
    st.dataframe(deployment_df, use_container_width=True)
    
    # Summary charts
    status_counts = deployment_df['Status'].value_counts()
    fig = px.pie(
        values=status_counts.values, 
        names=status_counts.index, 
        title="National Deployment Status Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown('<h1 class="main-header">🌊 Nigerian National Flood Prediction System</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.image("https://flagcdn.com/w320/ng.png", width=200)
    st.sidebar.title("🇳🇬 Nigeria Flood Prediction")
    
    # State selection
    states = get_nigerian_states()
    selected_state = st.sidebar.selectbox("Select State:", states)
    
    # Generate sample data for selected state
    data = generate_sample_data(selected_state)
    
    # Top metrics dashboard
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("🌧️ Rainfall (24h)", f"{data['rainfall']:.1f}mm", f"{data['rainfall_change']:+.1f}mm")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("🌿 NDVI Index", f"{data['ndvi']:.2f}", f"{data['ndvi_change']:+.2f}")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("📊 Flood Risk", f"{data['risk_level']}", f"{data['risk_probability']:.1f}%")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("🚨 Active Alerts", str(data['active_alerts']), "Updated now")
        st.markdown('</div>', unsafe_allow_html=True)
        
    # Risk alert banner
    risk_class = data['risk_level'].lower()
    alert_class = f"alert-{risk_class}" if risk_class in ['high', 'medium', 'low'] else "alert-low"
    
    st.markdown(f'<div class="{alert_class}">', unsafe_allow_html=True)
    st.markdown(f"**🚨 Current Risk Level for {selected_state}: {data['risk_level']}**")
    st.markdown(f"Flood probability: {data['risk_probability']:.1f}% | Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    st.markdown('</div>', unsafe_allow_html=True)
    st.write("") # Adds a tiny bit of spacing before tabs
    
    # Tab navigation
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Dashboard", "🗺️ Risk Maps", "📱 Alerts", "📈 Predictions", "🏛️ Federal"])
    
    with tab1:
        show_dashboard(selected_state, data)
    with tab2:
        show_risk_maps(selected_state, data)
    with tab3:
        show_alerts(selected_state, data)
    with tab4:
        show_predictions(selected_state, data)
    with tab5:
        show_federal_coordination()

if __name__ == "__main__":
    main()