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
# Constants
# -----------------------------------------------------------------------------
RISK_COLORS = {
    "Low": "#2E7D32",
    "Moderate": "#F9A825",
    "High": "#E65100",
    "Critical": "#C62828",
}
RISK_ORDER = ["Low", "Moderate", "High", "Critical"]
STATES = sorted(STATE_LGAS.keys())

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
  .main-header {font-size: 2.05rem; font-weight: 700; margin-bottom: 0.1rem; color: #0F4C3A;}
  .sub-header {color: #475569; font-size: 0.96rem; margin-bottom: 1.2rem;}
  div[data-testid="stMetric"] {
      background-color: rgba(15, 76, 58, 0.05);
      border-left: 4px solid #0F4C3A;
      border-radius: 10px;
      padding: 0.85rem 1rem;
  }
  footer {visibility: hidden;}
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
    st.subheader(f"📊 Rainfall Telemetry in {loc['lga']} LGA, {loc['state']}")
    if wx is None:
        st.warning("Live Open-Meteo telemetry is temporarily unavailable.")
    else:
        both = pd.concat([
            wx["past"].assign(Period="Observed (Past 7 Days)"),
            wx["future"].assign(Period="Forecast (Next 7 Days)"),
        ])
        fig = px.bar(
            both,
            x="date",
            y="rain_mm",
            color="Period",
            color_discrete_map={
                "Observed (Past 7 Days)": "#78909C",
                "Forecast (Next 7 Days)": "#0F4C3A",
            },
            labels={"date": "Date", "rain_mm": "Daily Precipitation (mm)", "Period": ""},
        )
        fig.update_layout(height=360, margin=dict(t=20, b=10), legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Source: Open-Meteo Telemetry API • Fetched {wx['fetched_at']:%d %b %Y, %H:%M} WAT")

    st.divider()
    st.subheader(f"📈 Verified NEMA / UN OCHA Historical Flood Records ({loc['state']} State)")
    state_hist = history_df[history_df["state"].str.lower() == loc["state"].lower()].copy()

    if state_hist.empty:
        st.info(
            f"No LGA-level rows recorded for {loc['state']} in the loaded NEMA/HDX subset yet. "
            f"National training dataset covers {len(history_df)} verified LGA flood records across Nigeria."
        )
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
    st.subheader(f"🗺️ LGA-Level ML Flood Risk Map — {loc['state']} State")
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
                "Marker Size": max(prob_val, 12.0),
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
                "Marker Size": 14.0 if tier == 2 else 10.0,
                "Risk Level": "Low",
                "Peak Risk Date": "Baseline Prior",
                "7-Day Rain (mm)": 0.0,
                "NIHSA Tier": "High Risk" if tier == 2 else "Moderate Risk",
            })

    if errors:
        st.caption(
            f"Note: Showing spatial baseline priors for {len(errors)} LGA(s) ({errors[0]})."
        )

    map_df = pd.DataFrame(rows)
    scatter_fn = getattr(px, "scatter_map", None) or px.scatter_mapbox
    style_key = "map_style" if hasattr(px, "scatter_map") else "mapbox_style"

    fig = scatter_fn(
        map_df,
        lat="Latitude",
        lon="Longitude",
        color="Risk Level",
        size="Marker Size",
        size_max=24,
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
        height=470,
        center={"lat": loc["lat"], "lon": loc["lon"]},
        **{style_key: "open-street-map"},
    )
    fig.update_layout(margin=dict(r=0, t=10, l=0, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        map_df[["LGA", "Risk Level", "Peak 7-Day Probability (%)", "Peak Risk Date", "7-Day Rain (mm)", "NIHSA Tier"]]
        .sort_values("Peak 7-Day Probability (%)", ascending=False),
        use_container_width=True,
        hide_index=True,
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
            marker_color=[RISK_COLORS.get(lvl, "#78909C") for lvl in ml_fc["risk_level"]],
            text=[f"{p:.1f}% ({lvl})" for p, lvl in zip(ml_fc["flood_probability"], ml_fc["risk_level"])],
            textposition="outside",
        )
    )
    fig.update_layout(
        height=380,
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
    st.dataframe(table, use_container_width=True, hide_index=True)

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

    st.info(
        f"7-Day Peak Risk for **{loc['lga']} LGA, {loc['state']}**: "
        f"**{peak_level}** ({peak_prob:.1f}% on {peak_date})"
    )

    col_lang, col_tier = st.columns(2)
    with col_lang:
        lang = st.selectbox("Alert Language (2G Feature-Phone Ready)", list(MULTILINGUAL_TEMPLATES.keys()))
    with col_tier:
        alert_tier = st.selectbox("Advisory Severity Template", RISK_ORDER, index=RISK_ORDER.index(peak_level))

    draft_msg = MULTILINGUAL_TEMPLATES[lang][alert_tier].format(
        lga=loc["lga"], state=loc["state"], prob=f"{peak_prob:.0f}"
    )[:SMS_MAX_CHARS]

    message = st.text_area(
        "Localized SMS Advisory (160-character 2G GSM compliant)",
        value=draft_msg,
        max_chars=SMS_MAX_CHARS,
    )
    st.caption(f"Character count: {len(message)}/{SMS_MAX_CHARS} characters ({lang})")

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

    st.sidebar.title("🇳🇬 Project Sentinel")
    st.sidebar.caption("Nigerian Flood Predictive Intelligence System")

    state = st.sidebar.selectbox("Select State", STATES, index=STATES.index("Kogi"))
    lga_options = [item[0] for item in STATE_LGAS[state]]
    selected_lga = st.sidebar.selectbox("Select Local Government Area (LGA)", lga_options)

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

    st.markdown('<div class="main-header">🌊 Project Sentinel: Flood Predictive Intelligence</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="sub-header">7-Day Anticipatory Flood Risk & Early Warning Hub • '
        f'<strong>{selected_lga} LGA, {state} State</strong></div>',
        unsafe_allow_html=True,
    )

    # Top KPI Strip
    if ml_fc is not None:
        today_row = ml_fc.iloc[0]
        peak_row = ml_fc.loc[ml_fc["flood_probability"].idxmax()]
        prob_txt = f"{today_row['flood_probability']:.1f}% ({today_row['risk_level']})"
        peak_txt = f"{peak_row['flood_probability']:.1f}% on {peak_row['date']}"
        rain7_txt = f"{peak_row['rain_7d_sum']:.1f} mm"
        soil_txt = f"{today_row['soil_moisture_latest']:.2f} m³/m³"
    else:
        prob_txt, peak_txt, rain7_txt, soil_txt = "n/a", "n/a", "n/a", "n/a"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🎯 Today's ML Flood Risk", prob_txt)
    c2.metric("📈 7-Day Peak Risk", peak_txt)
    c3.metric("🌧️ Peak 7-Day Cumulative Rain", rain7_txt)
    c4.metric("💧 Topsoil Saturation", soil_txt)

    if tier == 2:
        st.info(
            f"**NIHSA Priority Basin Notice:** {selected_lga} LGA ({state}) is classified as a high-vulnerability flood basin.",
            icon="ℹ️",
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
        "Project Sentinel • Federal College of Agriculture and Technology, Nabanje • "
        "Calibrated with NEMA & UN OCHA historical flood datasets and Open-Meteo telemetry."
    )


if __name__ == "__main__":
    main()
