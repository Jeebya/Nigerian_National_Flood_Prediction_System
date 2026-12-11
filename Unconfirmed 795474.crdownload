"""
Project Sentinel: Nigerian Flood Predictive Intelligence System
Lead Institution: Federal College of Agriculture and Technology, Nabanje
"""

import hmac
import os
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

from src.data_ingestion import SEED_FLOOD_EVENTS, STATE_LGAS
from src.ml_engine import FloodPredictionEngine

st.set_page_config(
    page_title="Project Sentinel • Nigerian Flood Predictive Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Constants & Theme Tokens
# -----------------------------------------------------------------------------
RISK_COLORS = {
    "Low": "#10B981",
    "Moderate": "#F59E0B",
    "High": "#EA580C",
    "Critical": "#DC2626",
}
RISK_BG = {
    "Low": "rgba(16, 185, 129, 0.10)",
    "Moderate": "rgba(245, 158, 11, 0.12)",
    "High": "rgba(234, 88, 12, 0.12)",
    "Critical": "rgba(220, 38, 38, 0.14)",
}
RISK_ORDER = ["Low", "Moderate", "High", "Critical"]
STATES = sorted(STATE_LGAS.keys())

DEMO_PRESETS = [
    ("🌊 Lokoja, Kogi (Confluence)", "Kogi", "Lokoja"),
    ("🌊 Yenagoa, Bayelsa (Delta)", "Bayelsa", "Yenagoa"),
    ("🌊 Maiduguri, Borno (Chad Basin)", "Borno", "Maiduguri"),
    ("🌾 Katsina, Katsina (Sahel)", "Katsina", "Katsina"),
]

FIELD_ACTIONS = {
    "Low": (
        "Routine Monitoring & Canal Maintenance",
        "Hydro-meteorological indicators remain within normal seasonal thresholds. Continue standard agricultural operations and routine drainage clearing.",
    ),
    "Moderate": (
        "Preparedness Watch & Farm Input Protection",
        "Elevated soil moisture or rainfall accumulation detected. Inspect community culverts, elevate stored grain/fertilizer, and monitor daily river gauges.",
    ),
    "High": (
        "Pre-Emptive Harvest & Livestock Relocation Advisory",
        "High 7-day flood probability. Harvest mature floodplain crops immediately, move livestock to upland grazing corridors, and alert ward focal persons.",
    ),
    "Critical": (
        "Immediate Evacuation & Emergency Response Protocol",
        "Severe inundation risk imminent. Activate SEMA/NEMA local response teams, evacuate low-lying settlements, and broadcast multilingual 2G SMS warnings.",
    ),
}

SMS_MAX_CHARS = 160
SMS_MAX_RECIPIENTS = 20
SMS_COOLDOWN_SECONDS = 60

MULTILINGUAL_TEMPLATES = {
    "English": {
        "Critical": "CRITICAL FLOOD ALERT ({lga}, {state}): Severe flood probability ({prob}%). Evacuate low-lying areas immediately and secure livestock/grain.",
        "High": "FLOOD WARNING ({lga}, {state}): High flood risk ({prob}%) in next 7 days. Harvest mature crops, clear drains, and prepare to move to higher ground.",
        "Moderate": "FLOOD WATCH ({lga}, {state}): Moderate flood risk ({prob}%). Monitor river levels, clear waterways, and safeguard farm inputs.",
        "Low": "FLOOD ADVISORY ({lga}, {state}): Low flood risk ({prob}%) over next 7 days. Normal agricultural and community operations.",
    },
    "Hausa": {
        "Critical": "GARGADIN AMBALIYA ({lga}, {state}): Hadarin ambaliya mai tsanani ({prob}%). A bar wuraren kwari yanzu, a kwashe dabbobi da amfanin gona.",
        "High": "SANARWAR AMBALIYA ({lga}, {state}): Babban hadarin ambaliya ({prob}%) nan da kwana 7. A girbe amfanin gona da ya nuna, a share magudanan ruwa.",
        "Moderate": "KULA DA AMBALIYA ({lga}, {state}): Matsakaicin hadarin ambaliya ({prob}%). A lura da karuwar ruwan kogi kuma a tsare kayan gona.",
        "Low": "SHAWARAR YANAYI ({lga}, {state}): Karancin hadarin ambaliya ({prob}%) nan da kwana 7. A ci gaba da harkokin noma cikin aminci.",
    },
    "Yoruba": {
        "Critical": "IKILO IKUN OMI NLA ({lga}, {state}): Ewu ikun omi ga pupo ({prob}%). E kuro ni agbegbe odo lesekese ki e si ko ohun-osin ati ere oko kuro.",
        "High": "IKILO IKUN OMI ({lga}, {state}): Ewu ikun omi wa ({prob}%) laarin ojo meje. E kore oko to ti gbo, e ko idoti kuro ni oju agbara.",
        "Moderate": "AFUNNI IKUN OMI ({lga}, {state}): Ewu ikun omi die wa ({prob}%). E maa wo ipele omi odo ki e si daabo bo ohun elo oko.",
        "Low": "IMORAN OJU OJO ({lga}, {state}): Ewu ikun omi kere ({prob}%) laarin ojo meje. E le maa baa ise oko ati ojojumo lo.",
    },
    "Igbo": {
        "Critical": "OKU MBEREDE IDEI MMIRI ({lga}, {state}): Ihe ize ndu idei mmiri di elu ({prob}%). Puo n'ebe di ala ozugbo ma chekwaa anu ulo na ihe ubi.",
        "High": "IDO AKA NA NTI IDEI MMIRI ({lga}, {state}): Idei mmiri nwere ike ime ({prob}%) n'ubochi 7. Were ihe ubi chara acha ma kpochaa uzo mmiri.",
        "Moderate": "NLEKOTA IDEI MMIRI ({lga}, {state}): Ihe ize ndu idei mmiri di ntakiri ({prob}%). Lezienu mmiri osimiri anya ma chekwaa ngwa oru ugbo.",
        "Low": "OZI IHU IGWE ({lga}, {state}): Ihe ize ndu idei mmiri di ala ({prob}%) n'ubochi 7. Gaanu n'ihu n'oru ugbo na azumahia n'udo.",
    },
    "Nigerian Pidgin": {
        "Critical": "SHARP FLOOD ALERT ({lga}, {state}): Heavy flood danger ({prob}%) dey come! Comot from water-side area now-now, carry family and farm things go high ground.",
        "High": "FLOOD WARNING ({lga}, {state}): High flood risk ({prob}%) within 7 days. Harvest crop wey don ripe, clear gutter, and ready to move.",
        "Moderate": "FLOOD WATCH ({lga}, {state}): Moderate flood risk ({prob}%). Dey watch river level well-well and protect your farm goods.",
        "Low": "FLOOD UPDATE ({lga}, {state}): Flood risk low ({prob}%) for next 7 days. Continue normal farm and daily work.",
    },
}

CUSTOM_CSS = """
<style>
  /* Global layout & typography */
  .block-container {
      padding-top: 1.35rem;
      padding-bottom: 2rem;
      max-width: 1320px;
  }
  footer {visibility: hidden;}

  /* Hero Command Banner */
  .sentinel-hero {
      background: linear-gradient(135deg, #072A20 0%, #0F4C3A 62%, #16654E 100%);
      border: 1px solid rgba(212, 175, 55, 0.35);
      border-radius: 16px;
      padding: 1.35rem 1.65rem;
      margin-bottom: 1.15rem;
      color: #FFFFFF;
      box-shadow: 0 10px 28px rgba(7, 42, 32, 0.16);
  }
  .hero-top-row {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.6rem;
      margin-bottom: 0.45rem;
  }
  .hero-badge {
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      background: rgba(255, 255, 255, 0.12);
      border: 1px solid rgba(255, 255, 255, 0.22);
      border-radius: 999px;
      padding: 0.22rem 0.75rem;
      font-size: 0.75rem;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: #ECFDF5;
  }
  .hero-gold-badge {
      background: rgba(212, 175, 55, 0.20);
      border: 1px solid rgba(212, 175, 55, 0.55);
      color: #FDE68A;
  }
  .hero-title {
      font-size: 1.78rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      margin: 0.15rem 0 0.25rem 0;
      color: #FFFFFF;
  }
  .hero-sub {
      font-size: 0.94rem;
      color: #D1FAE5;
      margin: 0;
  }

  /* Modern KPI Cards */
  .kpi-card {
      background: var(--secondary-background-color, #F8FAFC);
      border: 1px solid rgba(148, 163, 184, 0.25);
      border-radius: 14px;
      padding: 1rem 1.15rem;
      height: 100%;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
      transition: transform 0.15s ease;
  }
  .kpi-label {
      font-size: 0.78rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      opacity: 0.78;
      margin-bottom: 0.35rem;
  }
  .kpi-value {
      font-size: 1.55rem;
      font-weight: 800;
      line-height: 1.15;
      margin-bottom: 0.3rem;
  }
  .kpi-foot {
      font-size: 0.80rem;
      opacity: 0.82;
  }
  .risk-pill {
      display: inline-block;
      padding: 0.14rem 0.55rem;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 700;
      color: #FFFFFF;
      vertical-align: middle;
      margin-left: 0.35rem;
  }

  /* Field Protocol Strip */
  .protocol-box {
      border-radius: 12px;
      padding: 0.85rem 1.1rem;
      margin: 0.75rem 0 1.05rem 0;
      border-left: 5px solid #0F4C3A;
  }
  .protocol-title {
      font-weight: 700;
      font-size: 0.93rem;
      margin-bottom: 0.15rem;
  }
  .protocol-body {
      font-size: 0.87rem;
      opacity: 0.9;
  }

  /* Styled Navigation Tabs */
  button[data-baseweb="tab"] {
      font-weight: 600 !important;
      font-size: 0.92rem !important;
      padding: 0.55rem 0.95rem !important;
  }

  /* 2G Handset SMS Mockup */
  .phone-frame {
      background: #1E293B;
      border: 3px solid #334155;
      border-radius: 26px;
      padding: 1rem 0.95rem 1.15rem 0.95rem;
      color: #F8FAFC;
      box-shadow: 0 12px 26px rgba(15, 23, 42, 0.22);
      max-width: 340px;
      margin: 0 auto;
  }
  .phone-notch {
      width: 68px;
      height: 6px;
      background: #475569;
      border-radius: 999px;
      margin: 0 auto 0.75rem auto;
  }
  .phone-status {
      display: flex;
      justify-content: space-between;
      font-size: 0.70rem;
      color: #94A3B8;
      border-bottom: 1px solid #334155;
      padding-bottom: 0.4rem;
      margin-bottom: 0.65rem;
  }
  .phone-sender {
      font-size: 0.80rem;
      font-weight: 700;
      color: #34D399;
      margin-bottom: 0.45rem;
  }
  .phone-bubble {
      background: #0F172A;
      border: 1px solid #334155;
      border-radius: 14px 14px 14px 4px;
      padding: 0.75rem 0.85rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.81rem;
      line-height: 1.42;
      color: #F1F5F9;
      word-wrap: break-word;
  }
  .phone-meta {
      font-size: 0.70rem;
      color: #94A3B8;
      margin-top: 0.5rem;
      text-align: right;
  }
</style>
"""


def find_events_csv() -> str | None:
    for candidate in ("data/nema_hdx_lga_events.csv", "nema_hdx_lga_events.csv"):
        if Path(candidate).exists():
            return candidate
    return None


# -----------------------------------------------------------------------------
# Cached Model & Data Loaders
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initializing & calibrating Project Sentinel ML engine...")
def get_ml_engine() -> FloodPredictionEngine:
    engine = FloodPredictionEngine()
    if engine.model is None:
        engine.train(events_csv=find_events_csv(), force_rebuild=False)
    return engine


@st.cache_data(show_spinner=False)
def load_nema_history() -> pd.DataFrame:
    csv_file = find_events_csv()
    seed_df = pd.DataFrame(
        SEED_FLOOD_EVENTS, columns=["state", "lga", "event_date", "affected_pop"]
    )
    if csv_file:
        df = pd.read_csv(csv_file)
        df = pd.concat([df, seed_df], ignore_index=True).drop_duplicates(
            subset=["state", "lga", "event_date"]
        )
    else:
        df = seed_df
    df["event_date"] = pd.to_datetime(df["event_date"])
    return df.sort_values(["event_date", "affected_pop"], ascending=[False, False]).reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_observed_and_forecast(lat: float, lon: float):
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": "precipitation_sum",
                "hourly": "soil_moisture_0_to_1cm",
                "past_days": 7,
                "forecast_days": 7,
                "timezone": "Africa/Lagos",
            },
            timeout=10,
        )
        r.raise_for_status()
        js = r.json()
    except (requests.RequestException, ValueError):
        return None

    daily = pd.DataFrame({
        "date": pd.to_datetime(js["daily"]["time"]),
        "rain_mm": pd.to_numeric(js["daily"]["precipitation_sum"], errors="coerce"),
    })
    hourly = pd.DataFrame({
        "time": pd.to_datetime(js["hourly"]["time"]),
        "soil": pd.to_numeric(js["hourly"]["soil_moisture_0_to_1cm"], errors="coerce"),
    })
    hourly["date"] = hourly["time"].dt.normalize()
    daily["soil"] = daily["date"].map(hourly.groupby("date")["soil"].mean())

    today = pd.Timestamp.now(tz="Africa/Lagos").normalize().tz_localize(None)
    return {
        "past": daily[daily["date"] < today].reset_index(drop=True),
        "future": daily[daily["date"] >= today].reset_index(drop=True),
        "elevation_m": js.get("elevation"),
        "fetched_at": datetime.now(),
    }


@st.cache_data(ttl=1800, show_spinner=False)
def run_lga_ml_forecast(state: str, lga: str) -> pd.DataFrame:
    engine = get_ml_engine()
    return engine.predict_7day_lga_risk(state, lga)


# -----------------------------------------------------------------------------
# SMS Helpers
# -----------------------------------------------------------------------------
def normalise_ng_number(raw: str):
    digits = re.sub(r"\D", "", raw)
    if digits.startswith("234"):
        digits = digits[3:]
    digits = digits.lstrip("0")
    if len(digits) != 10 or digits[0] not in "789":
        return None
    return "+234" + digits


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
    except Exception as e:
        return False, str(e)


def dispatcher_unlocked() -> bool:
    password = os.getenv("DISPATCH_PASSWORD")
    if not password:
        st.info("SMS dispatch is locked. Set DISPATCH_PASSWORD in Space Secrets to enable live sending.")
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
# Tab Views
# -----------------------------------------------------------------------------
def show_overview_and_history(loc, wx, history_df):
    st.subheader(f"📊 Hydro-Meteorological Telemetry — {loc['lga']} LGA, {loc['state']}")
    if wx is None:
        st.warning("Live Open-Meteo telemetry is temporarily unavailable.")
    else:
        both = pd.concat([
            wx["past"].assign(Period="Observed (Past 7 Days)"),
            wx["future"].assign(Period="Forecast (Next 7 Days)"),
        ], ignore_index=True)

        fig = make_subplots(specs=[[{"secondary_y": True}]])
        for period, color in [
            ("Observed (Past 7 Days)", "#64748B"),
            ("Forecast (Next 7 Days)", "#0F4C3A"),
        ]:
            sub = both[both["Period"] == period]
            fig.add_trace(
                go.Bar(
                    x=sub["date"],
                    y=sub["rain_mm"],
                    name=period,
                    marker_color=color,
                    opacity=0.88,
                ),
                secondary_y=False,
            )

        fig.add_trace(
            go.Scatter(
                x=both["date"],
                y=both["soil"],
                name="Topsoil Moisture (m³/m³)",
                mode="lines+markers",
                line=dict(color="#D97706", width=2.5),
                marker=dict(size=6),
            ),
            secondary_y=True,
        )
        fig.update_layout(
            height=385,
            barmode="group",
            margin=dict(t=25, b=10, l=10, r=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            hovermode="x unified",
        )
        fig.update_yaxes(title_text="Daily Precipitation (mm)", secondary_y=False)
        fig.update_yaxes(title_text="Topsoil Moisture (m³/m³)", secondary_y=True, range=[0, 0.55])
        st.plotly_chart(fig, use_container_width=True)

        elev_note = f" • Elevation: {wx['elevation_m']:.0f} m" if wx.get("elevation_m") is not None else ""
        st.caption(
            f"Source: Open-Meteo Telemetry API • Fetched {wx['fetched_at']:%d %b %Y, %H:%M} WAT{elev_note}"
        )

    st.divider()
    st.subheader(f"📈 Verified NEMA / UN OCHA Historical Flood Records ({loc['state']} State)")
    state_hist = history_df[history_df["state"].str.lower() == loc["state"].lower()].copy()

    if state_hist.empty:
        st.info(
            f"No LGA-level rows recorded for {loc['state']} in the loaded NEMA/HDX subset yet. "
            f"National training dataset covers {len(history_df)} verified LGA flood records across Nigeria."
        )
        top_states = (
            history_df.groupby("state", as_index=False)["affected_pop"]
            .sum()
            .sort_values("affected_pop", ascending=False)
            .head(8)
        )
        fig_nat = px.bar(
            top_states,
            x="state",
            y="affected_pop",
            title="National Benchmark: Top Flood-Impacted States (NEMA / UN OCHA Records)",
            labels={"state": "State", "affected_pop": "Total Displaced / Affected Population"},
            color_discrete_sequence=["#0F4C3A"],
        )
        fig_nat.update_layout(height=300, margin=dict(t=40, b=10))
        st.plotly_chart(fig_nat, use_container_width=True)
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Recorded Flood Events", f"{len(state_hist)}")
        m2.metric("Affected LGAs Logged", f"{state_hist['lga'].nunique()}")
        m3.metric("Total People Affected", f"{int(state_hist['affected_pop'].sum()):,}")

        disp = state_hist.assign(
            Date=state_hist["event_date"].dt.strftime("%Y-%m-%d"),
            LGA=state_hist["lga"],
            **{"People Affected (NEMA/OCHA)": state_hist["affected_pop"]},
        )[["Date", "LGA", "People Affected (NEMA/OCHA)"]]
        st.dataframe(disp, use_container_width=True, hide_index=True)


def show_lga_risk_map(loc):
    col_head, col_style = st.columns([3, 1])
    with col_head:
        st.subheader(f"🗺️ LGA-Level Spatial Flood Risk Map — {loc['state']} State")
    with col_style:
        basemap = st.selectbox(
            "Basemap Theme",
            ["carto-positron", "open-street-map", "carto-darkmatter"],
            index=0,
        )

    state_items = STATE_LGAS[loc["state"]]
    rows = []
    errors = []
    for lga_name, lat, lon, tier in state_items:
        try:
            fc = run_lga_ml_forecast(loc["state"], lga_name)
            peak_row = fc.loc[fc["flood_probability"].idxmax()]
            prob_val = float(peak_row["flood_probability"])
            rows.append({
                "LGA": lga_name,
                "Latitude": lat,
                "Longitude": lon,
                "Peak 7-Day Probability (%)": prob_val,
                "Marker Size": max(prob_val, 14.0),
                "Risk Level": peak_row["risk_level"],
                "Peak Risk Date": peak_row["date"],
                "7-Day Rain (mm)": round(float(peak_row["rain_7d_sum"]), 1),
                "NIHSA Tier": "High Risk" if tier == 2 else "Moderate Risk",
            })
        except Exception as exc:
            errors.append(f"{lga_name}: {exc}")
            rows.append({
                "LGA": lga_name,
                "Latitude": lat,
                "Longitude": lon,
                "Peak 7-Day Probability (%)": 15.0 if tier == 2 else 5.0,
                "Marker Size": 15.0 if tier == 2 else 11.0,
                "Risk Level": "Low",
                "Peak Risk Date": "Baseline Prior",
                "7-Day Rain (mm)": 0.0,
                "NIHSA Tier": "High Risk" if tier == 2 else "Moderate Risk",
            })

    if errors:
        st.caption(f"Note: Showing spatial baseline priors for {len(errors)} LGA(s) ({errors[0]}).")

    map_df = pd.DataFrame(rows)
    top_lga_row = map_df.loc[map_df["Peak 7-Day Probability (%)"].idxmax()]

    s1, s2, s3 = st.columns(3)
    s1.metric("Monitored Priority LGAs", f"{len(map_df)} LGAs")
    s2.metric("Highest-Risk LGA in State", f"{top_lga_row['LGA']}")
    s3.metric(
        "State Peak Probability",
        f"{top_lga_row['Peak 7-Day Probability (%)']:.1f}% ({top_lga_row['Risk Level']})",
    )

    scatter_fn = getattr(px, "scatter_map", None) or px.scatter_mapbox
    style_key = "map_style" if hasattr(px, "scatter_map") else "mapbox_style"

    fig = scatter_fn(
        map_df,
        lat="Latitude",
        lon="Longitude",
        color="Risk Level",
        size="Marker Size",
        size_max=26,
        hover_name="LGA",
        hover_data={
            "Peak 7-Day Probability (%)": True,
            "Peak Risk Date": True,
            "7-Day Rain (mm)": True,
            "NIHSA Tier": True,
            "Marker Size": False,
            "Latitude": False,
            "Longitude": False,
        },
        color_discrete_map=RISK_COLORS,
        category_orders={"Risk Level": RISK_ORDER},
        zoom=7,
        height=460,
        center={"lat": loc["lat"], "lon": loc["lon"]},
        **{style_key: basemap},
    )
    fig.update_layout(margin=dict(r=0, t=8, l=0, b=0))
    st.plotly_chart(fig, use_container_width=True)

    sorted_df = map_df[
        ["LGA", "Risk Level", "Peak 7-Day Probability (%)", "Peak Risk Date", "7-Day Rain (mm)", "NIHSA Tier"]
    ].sort_values("Peak 7-Day Probability (%)", ascending=False)

    st.dataframe(
        sorted_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Peak 7-Day Probability (%)": st.column_config.ProgressColumn(
                "Peak 7-Day Probability (%)",
                min_value=0.0,
                max_value=100.0,
                format="%.1f%%",
            )
        },
    )


def show_ml_forecast_and_validation(loc, ml_fc):
    st.subheader(f"🤖 7-Day Ensemble ML Flood Outlook — {loc['lga']} LGA, {loc['state']}")
    if ml_fc is None:
        st.warning("ML forecast unavailable right now.")
        return

    fig = go.Figure(
        go.Bar(
            x=ml_fc["date"],
            y=ml_fc["flood_probability"],
            marker_color=[RISK_COLORS.get(lvl, "#64748B") for lvl in ml_fc["risk_level"]],
            text=[f"{p:.1f}% ({lvl})" for p, lvl in zip(ml_fc["flood_probability"], ml_fc["risk_level"])],
            textposition="outside",
        )
    )
    fig.add_hline(y=25, line_dash="dot", line_color="#F59E0B", annotation_text="Moderate (25%)")
    fig.add_hline(y=50, line_dash="dash", line_color="#EA580C", annotation_text="High (50%)")
    fig.add_hline(y=75, line_dash="dash", line_color="#DC2626", annotation_text="Critical (75%)")
    fig.update_layout(
        height=390,
        margin=dict(t=30, b=10),
        xaxis_title="Forecast Date",
        yaxis_title="Predicted Flood Probability (%)",
        yaxis_range=[0, 110],
    )
    st.plotly_chart(fig, use_container_width=True)

    table = ml_fc.rename(
        columns={
            "date": "Date",
            "rain_1d": "Daily Rain (mm)",
            "rain_7d_sum": "7-Day Cumulative Rain (mm)",
            "soil_moisture_latest": "Topsoil Moisture (m³/m³)",
            "flood_probability": "Flood Probability (%)",
            "risk_level": "Risk Classification",
        }
    )
    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Flood Probability (%)": st.column_config.ProgressColumn(
                "Flood Probability (%)",
                min_value=0.0,
                max_value=100.0,
                format="%.1f%%",
            )
        },
    )

    st.divider()
    st.subheader("📐 Model Architecture & Stratified Cross-Validation Metrics")
    engine = get_ml_engine()
    metrics = engine.metrics or {}
    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ROC-AUC (5-Fold CV)", f"{metrics.get('roc_auc', 0):.3f}")
        c2.metric("Precision", f"{metrics.get('precision', 0):.3f}")
        c3.metric("Recall", f"{metrics.get('recall', 0):.3f}")
        c4.metric("F1-Score", f"{metrics.get('f1_score', 0):.3f}")
        st.caption(
            f"Trained on {metrics.get('samples_total', 0)} labeled LGA-date windows "
            f"({metrics.get('flood_events', 0)} NEMA/UN OCHA flood events + "
            f"{metrics.get('control_events', 0)} seasonal control windows) using a Soft-Voting "
            "Random Forest + Gradient Boosting Ensemble across 11 hydro-meteorological features."
        )


def show_multilingual_alerts(loc, ml_fc):
    st.subheader("📲 Multilingual Last-Mile SMS Early Warning Center")
    if ml_fc is not None:
        peak_idx = ml_fc["flood_probability"].idxmax()
        peak_level = ml_fc.loc[peak_idx, "risk_level"]
        peak_prob = ml_fc.loc[peak_idx, "flood_probability"]
        peak_date = ml_fc.loc[peak_idx, "date"]
    else:
        peak_level, peak_prob, peak_date = "Low", 10.0, "N/A"

    col_editor, col_phone = st.columns([1.45, 1.0], gap="large")

    with col_editor:
        st.info(
            f"7-Day Peak Risk for **{loc['lga']} LGA, {loc['state']}**: "
            f"**{peak_level}** ({peak_prob:.1f}% on {peak_date})"
        )
        c_lang, c_tier = st.columns(2)
        with c_lang:
            lang = st.selectbox("Alert Language (2G Ready)", list(MULTILINGUAL_TEMPLATES.keys()))
        with c_tier:
            alert_tier = st.selectbox("Advisory Severity", RISK_ORDER, index=RISK_ORDER.index(peak_level))

        draft_msg = MULTILINGUAL_TEMPLATES[lang][alert_tier].format(
            lga=loc["lga"], state=loc["state"], prob=f"{peak_prob:.0f}"
        )[:SMS_MAX_CHARS]

        message = st.text_area(
            "Localized SMS Advisory (160-character 2G GSM compliant)",
            value=draft_msg,
            max_chars=SMS_MAX_CHARS,
            height=110,
        )
        st.caption(f"GSM Payload: {len(message)}/{SMS_MAX_CHARS} chars (1 SMS page • {lang})")

    with col_phone:
        sender_label = os.getenv("AT_SENDER_ID", "SENTINEL")
        safe_preview = (
            message.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        st.markdown(
            f"""
            <div class="phone-frame">
              <div class="phone-notch"></div>
              <div class="phone-status">
                <span>📶 MTN / Airtel 2G</span>
                <span>🔋 94%</span>
              </div>
              <div class="phone-sender">From: {sender_label}</div>
              <div class="phone-bubble">{safe_preview}</div>
              <div class="phone-meta">{len(message)}/160 chars • {lang}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    if not dispatcher_unlocked():
        return

    numbers_raw = st.text_area(
        "Recipient mobile numbers (comma or new line separated)",
        placeholder="0803 000 0000, 0806 000 0000",
    )
    parsed = [n for n in re.split(r"[,\n]", numbers_raw) if n.strip()]
    valid = list(dict.fromkeys([v for v in (normalise_ng_number(n) for n in parsed) if v]))
    invalid = [n.strip() for n in parsed if not normalise_ng_number(n)]

    if invalid:
        st.warning("Invalid Nigerian mobile numbers skipped: " + ", ".join(invalid))

    wait = SMS_COOLDOWN_SECONDS - (time.time() - st.session_state.get("last_send", 0))
    blocked = not valid or not message.strip() or len(valid) > SMS_MAX_RECIPIENTS or wait > 0
    confirm = st.checkbox(f"Confirm dispatch to {len(valid)} verified recipient(s).")

    if st.button("Send Multilingual SMS Alert", type="primary", disabled=blocked or not confirm, use_container_width=True):
        with st.spinner("Dispatching via Africa's Talking SMS Gateway..."):
            ok, details = send_sms(valid, message.strip())
        st.session_state.last_send = time.time()
        if ok:
            st.success(f"Dispatched to {len(valid)} recipient(s).")
            with st.expander("Gateway Response"):
                st.json(details)
        else:
            st.error(f"SMS dispatch failed: {details}")


def show_project_status():
    st.subheader("🏛️ Project Sentinel • System Architecture & Institutional Status")
    st.markdown(
        "**Lead Host Institution:** Federal College of Agriculture and Technology, Nabanje (TETFAIR 2027)\n\n"
        "**Research & Engineering Team:** Sada Dansabo (Team Lead), Mus'ab Abdussamad Umar (Assistant Technical Lead), "
        "Umar Faruk Lawal (Business Development Lead)"
    )
    st.divider()
    status = pd.DataFrame(
        [
            ("NEMA / UN OCHA Historical Dataset", "Live", "114+ normalized LGA flood records (2022–2025) integrated"),
            ("Ensemble ML Forecasting Engine", "Live", "Soft-voting Random Forest + Gradient Boosting (11 features)"),
            ("State & LGA Spatial Coverage", "Live", "All 36 States + FCT with priority flood-basin LGAs"),
            ("Live Weather & Soil Telemetry", "Live", "Open-Meteo 7-day trailing + 7-day forecast window"),
            ("Multilingual 2G SMS Templates", "Live", "English, Hausa, Yoruba, Igbo & Nigerian Pidgin (≤160 chars)"),
            ("Africa's Talking SMS Gateway", "Live (Protected)", "Operator password-protected live & sandbox dispatch"),
        ],
        columns=["System Module", "Status", "Implementation Details"],
    )
    st.dataframe(status, use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# Main Application Entrypoint
# -----------------------------------------------------------------------------
def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if "selected_state" not in st.session_state:
        st.session_state.selected_state = "Kogi"
    if "selected_lga" not in st.session_state:
        st.session_state.selected_lga = "Lokoja"

    st.sidebar.markdown("### 🇳🇬 Project Sentinel")
    st.sidebar.caption("Anticipatory Flood Intelligence • Nigeria")

    st.sidebar.markdown("**Quick Basin Jump**")
    for label, p_state, p_lga in DEMO_PRESETS:
        if st.sidebar.button(label, use_container_width=True):
            st.session_state.selected_state = p_state
            st.session_state.selected_lga = p_lga
            st.rerun()

    st.sidebar.divider()
    state = st.sidebar.selectbox(
        "Select State",
        STATES,
        index=STATES.index(st.session_state.selected_state),
    )
    st.session_state.selected_state = state

    lga_options = [item[0] for item in STATE_LGAS[state]]
    default_lga_idx = (
        lga_options.index(st.session_state.selected_lga)
        if st.session_state.selected_lga in lga_options
        else 0
    )
    selected_lga = st.sidebar.selectbox(
        "Select Local Government Area (LGA)",
        lga_options,
        index=default_lga_idx,
    )
    st.session_state.selected_lga = selected_lga

    lat, lon, tier = next(
        (la, lo, tr) for lg, la, lo, tr in STATE_LGAS[state] if lg == selected_lga
    )
    loc = {"state": state, "lga": selected_lga, "lat": lat, "lon": lon, "tier": tier}

    if st.sidebar.button("🔄 Refresh Live Telemetry", use_container_width=True):
        fetch_observed_and_forecast.clear()
        run_lga_ml_forecast.clear()
        st.toast("Live telemetry & ML forecast refreshed", icon="🔄")

    history_df = load_nema_history()
    with st.spinner(f"Running 7-day ML forecast for {selected_lga}, {state}..."):
        wx = fetch_observed_and_forecast(lat, lon)
        try:
            ml_fc = run_lga_ml_forecast(state, selected_lga)
        except Exception as exc:
            st.warning(f"Live ML forecast notice: {exc}")
            ml_fc = None

    basin_badge = (
        '<span class="hero-badge hero-gold-badge">⚠️ NIHSA High-Vulnerability Basin</span>'
        if tier == 2
        else '<span class="hero-badge">📍 NIHSA Moderate-Risk Basin</span>'
    )
    st.markdown(
        f"""
        <div class="sentinel-hero">
          <div class="hero-top-row">
            <span class="hero-badge">● Live Telemetry • Open-Meteo + Ensemble ML</span>
            {basin_badge}
          </div>
          <div class="hero-title">🌊 Project Sentinel: Flood Predictive Intelligence</div>
          <p class="hero-sub">
            7-Day Anticipatory Early Warning Hub • <strong>{selected_lga} LGA, {state} State</strong>
            ({lat:.3f}°N, {lon:.3f}°E)
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top KPI Cards
    if ml_fc is not None:
        today_row = ml_fc.iloc[0]
        peak_row = ml_fc.loc[ml_fc["flood_probability"].idxmax()]
        today_lvl = today_row["risk_level"]
        peak_lvl = peak_row["risk_level"]
        today_prob = f"{today_row['flood_probability']:.1f}%"
        peak_prob = f"{peak_row['flood_probability']:.1f}%"
        peak_date = peak_row["date"]
        rain7_txt = f"{peak_row['rain_7d_sum']:.1f} mm"
        max1d_txt = f"Daily peak: {ml_fc['rain_1d'].max():.1f} mm"
        soil_val = float(today_row["soil_moisture_latest"])
        soil_txt = f"{soil_val:.2f} m³/m³"
        soil_state = (
            "Saturated (>0.35)"
            if soil_val >= 0.35
            else ("Moist (0.20–0.35)" if soil_val >= 0.20 else "Dry / Low (<0.20)")
        )
    else:
        today_lvl, peak_lvl = "Low", "Low"
        today_prob, peak_prob, peak_date = "n/a", "n/a", "N/A"
        rain7_txt, max1d_txt, soil_txt, soil_state = "n/a", "No telemetry", "n/a", "No telemetry"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 4px solid {RISK_COLORS[today_lvl]};">
              <div class="kpi-label">🎯 Today's ML Flood Risk</div>
              <div class="kpi-value">{today_prob}<span class="risk-pill" style="background:{RISK_COLORS[today_lvl]};">{today_lvl}</span></div>
              <div class="kpi-foot">24-hour ensemble probability</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 4px solid {RISK_COLORS[peak_lvl]};">
              <div class="kpi-label">📈 7-Day Peak Risk</div>
              <div class="kpi-value">{peak_prob}<span class="risk-pill" style="background:{RISK_COLORS[peak_lvl]};">{peak_lvl}</span></div>
              <div class="kpi-foot">Peak window: {peak_date}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 4px solid #0F4C3A;">
              <div class="kpi-label">🌧️ 7-Day Cumulative Rain</div>
              <div class="kpi-value">{rain7_txt}</div>
              <div class="kpi-foot">{max1d_txt}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 4px solid #D97706;">
              <div class="kpi-label">💧 Topsoil Saturation</div>
              <div class="kpi-value">{soil_txt}</div>
              <div class="kpi-foot">{soil_state}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Field Action Protocol Banner
    proto_title, proto_body = FIELD_ACTIONS[peak_lvl]
    st.markdown(
        f"""
        <div class="protocol-box" style="background:{RISK_BG[peak_lvl]}; border-left-color:{RISK_COLORS[peak_lvl]};">
          <div class="protocol-title">🧭 Recommended Action Protocol ({peak_lvl} Risk): {proto_title}</div>
          <div class="protocol-body">{proto_body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    t1, t2, t3, t4, t5 = st.tabs([
        "📊 Rainfall & History",
        "🗺️ LGA Risk Map",
        "🤖 7-Day ML Outlook",
        "📲 Multilingual Alerts",
        "🏛️ System Status",
    ])
    with t1:
        show_overview_and_history(loc, wx, history_df)
    with t2:
        show_lga_risk_map(loc)
    with t3:
        show_ml_forecast_and_validation(loc, ml_fc)
    with t4:
        show_multilingual_alerts(loc, ml_fc)
    with t5:
        show_project_status()

    st.divider()
    st.caption(
        "Project Sentinel • Federal College of Agriculture and Technology, Nabanje (TETFAIR 2027) • "
        "Calibrated with NEMA & UN OCHA historical flood datasets and Open-Meteo telemetry."
    )


if __name__ == "__main__":
    main()
