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

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from src.data_ingestion import SEED_FLOOD_EVENTS, STATE_LGAS
from src.ml_engine import FloodPredictionEngine

st.set_page_config(
    page_title="Project Sentinel • Flood Intelligence",
    page_icon="🌊",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
RISK_COLORS = {
    "Low": "#10B981",
    "Moderate": "#F59E0B",
    "High": "#EA580C",
    "Critical": "#DC2626",
}
RISK_ORDER = ["Low", "Moderate", "High", "Critical"]
STATES = sorted(STATE_LGAS.keys())

ACTIONS = {
    "Low": "Normal conditions. Continue routine drainage maintenance and farm work.",
    "Moderate": "Watch advisory. Clear waterways and elevate stored grain or inputs.",
    "High": "Flood warning. Harvest mature crops and move livestock to higher ground.",
    "Critical": "Critical alert. Evacuate low-lying areas immediately and notify SEMA/NEMA.",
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

MINIMAL_CSS = """
<style>
  .block-container {
      padding-top: 1.1rem;
      padding-bottom: 2rem;
      max-width: 820px;
  }
  footer {visibility: hidden;}

  /* Minimalist Header */
  .sentinel-top {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 0.4rem;
      border-bottom: 1px solid rgba(148, 163, 184, 0.25);
      padding-bottom: 0.65rem;
      margin-bottom: 0.9rem;
  }
  .sentinel-title {
      font-size: 1.45rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      margin: 0;
  }
  .sentinel-loc {
      font-size: 0.85rem;
      opacity: 0.75;
  }
  .status-dot {
      display: inline-block;
      width: 8px;
      height: 8px;
      border-radius: 50%;
      margin-right: 6px;
  }

  /* Clean Flat Metric Tiles */
  div[data-testid="stMetric"] {
      background: transparent;
      border: 1px solid rgba(148, 163, 184, 0.24);
      border-radius: 12px;
      padding: 0.7rem 0.9rem;
  }
  div[data-testid="stMetricLabel"] {
      font-size: 0.78rem !important;
      opacity: 0.75;
  }
  div[data-testid="stMetricValue"] {
      font-size: 1.35rem !important;
      font-weight: 700 !important;
  }

  /* Single-line minimalist action note */
  .action-line {
      font-size: 0.86rem;
      padding: 0.6rem 0.85rem;
      border-radius: 10px;
      border: 1px solid rgba(148, 163, 184, 0.24);
      margin: 0.4rem 0 0.85rem 0;
  }

  /* Compact 1-row mobile tabs */
  button[data-baseweb="tab"] {
      font-size: 0.88rem !important;
      font-weight: 600 !important;
      padding: 0.45rem 0.75rem !important;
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
@st.cache_resource(show_spinner="Loading flood model...")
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
        "fetched_at": datetime.now(),
    }


@st.cache_data(ttl=1800, show_spinner=False)
def run_lga_ml_forecast(state: str, lga: str) -> pd.DataFrame:
    return get_ml_engine().predict_7day_lga_risk(state, lga)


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
        st.caption("SMS sending is disabled until DISPATCH_PASSWORD is set in Space Secrets.")
        return False
    if st.session_state.get("dispatch_ok"):
        return True
    entered = st.text_input("Operator password", type="password")
    if st.button("Unlock SMS"):
        if hmac.compare_digest(entered.encode(), password.encode()):
            st.session_state.dispatch_ok = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    return False


# -----------------------------------------------------------------------------
# Minimalist Tab Views
# -----------------------------------------------------------------------------
def tab_forecast(loc, ml_fc):
    if ml_fc is None:
        st.warning("Forecast temporarily unavailable.")
        return

    fig = go.Figure(
        go.Bar(
            x=ml_fc["date"],
            y=ml_fc["flood_probability"],
            marker_color=[RISK_COLORS.get(lvl, "#64748B") for lvl in ml_fc["risk_level"]],
            text=[f"{p:.0f}%" for p in ml_fc["flood_probability"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        height=270,
        margin=dict(t=20, b=10, l=0, r=0),
        xaxis_title=None,
        yaxis_title="Flood Risk (%)",
        yaxis_range=[0, 108],
        dragmode=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    compact_df = ml_fc.rename(
        columns={
            "date": "Date",
            "rain_1d": "Rain (mm)",
            "rain_7d_sum": "7d Rain (mm)",
            "soil_moisture_latest": "Soil",
            "flood_probability": "Risk (%)",
            "risk_level": "Level",
        }
    )[["Date", "Risk (%)", "Level", "Rain (mm)", "7d Rain (mm)"]]
    st.dataframe(compact_df, use_container_width=True, hide_index=True)

    metrics = get_ml_engine().metrics or {}
    if metrics:
        st.caption(
            f"Ensemble RF+GB • 5-Fold ROC-AUC: {metrics.get('roc_auc', 0):.3f} • "
            f"F1: {metrics.get('f1_score', 0):.3f} ({metrics.get('samples_total', 0)} training windows)"
        )


def tab_telemetry(loc, wx, history_df):
    if wx is None:
        st.warning("Live rainfall telemetry temporarily unavailable.")
    else:
        both = pd.concat([
            wx["past"].assign(Period="Observed"),
            wx["future"].assign(Period="Forecast"),
        ], ignore_index=True)
        fig = px.bar(
            both,
            x="date",
            y="rain_mm",
            color="Period",
            color_discrete_map={"Observed": "#94A3B8", "Forecast": "#0F4C3A"},
            labels={"date": "", "rain_mm": "Rain (mm)", "Period": ""},
        )
        fig.update_layout(
            height=265,
            margin=dict(t=10, b=10, l=0, r=0),
            legend=dict(orientation="h", y=1.12),
            dragmode=False,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption(f"Open-Meteo telemetry • Updated {wx['fetched_at']:%H:%M} WAT")

    state_hist = history_df[history_df["state"].str.lower() == loc["state"].lower()].copy()
    st.markdown(f"**Historical Flood Records ({loc['state']})**")
    if state_hist.empty:
        st.caption(f"No recorded events for {loc['state']} in the NEMA/UN OCHA subset.")
    else:
        disp = state_hist.assign(
            Date=state_hist["event_date"].dt.strftime("%Y-%m-%d"),
            LGA=state_hist["lga"],
            Affected=state_hist["affected_pop"],
        )[["Date", "LGA", "Affected"]]
        st.dataframe(disp, use_container_width=True, hide_index=True)


def tab_map(loc):
    state_items = STATE_LGAS[loc["state"]]
    rows = []
    for lga_name, lat, lon, tier in state_items:
        try:
            fc = run_lga_ml_forecast(loc["state"], lga_name)
            peak_row = fc.loc[fc["flood_probability"].idxmax()]
            prob_val = float(peak_row["flood_probability"])
            rows.append({
                "LGA": lga_name,
                "lat": lat,
                "lon": lon,
                "Risk (%)": prob_val,
                "size": max(prob_val, 14.0),
                "Level": peak_row["risk_level"],
                "Peak Date": peak_row["date"],
            })
        except Exception:
            rows.append({
                "LGA": lga_name,
                "lat": lat,
                "lon": lon,
                "Risk (%)": 15.0 if tier == 2 else 5.0,
                "size": 14.0,
                "Level": "Low",
                "Peak Date": "Prior",
            })

    map_df = pd.DataFrame(rows)
    scatter_fn = getattr(px, "scatter_map", None) or px.scatter_mapbox
    style_key = "map_style" if hasattr(px, "scatter_map") else "mapbox_style"

    fig = scatter_fn(
        map_df,
        lat="lat",
        lon="lon",
        color="Level",
        size="size",
        size_max=22,
        hover_name="LGA",
        hover_data={"Risk (%)": True, "Peak Date": True, "size": False, "lat": False, "lon": False},
        color_discrete_map=RISK_COLORS,
        category_orders={"Level": RISK_ORDER},
        zoom=6.5,
        height=320,
        center={"lat": loc["lat"], "lon": loc["lon"]},
        **{style_key: "carto-positron"},
    )
    fig.update_layout(margin=dict(r=0, t=0, l=0, b=0), legend=dict(orientation="h", y=1.02))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.dataframe(
        map_df[["LGA", "Level", "Risk (%)", "Peak Date"]].sort_values("Risk (%)", ascending=False),
        use_container_width=True,
        hide_index=True,
    )


def tab_alerts(loc, ml_fc):
    if ml_fc is not None:
        peak_idx = ml_fc["flood_probability"].idxmax()
        peak_level = ml_fc.loc[peak_idx, "risk_level"]
        peak_prob = ml_fc.loc[peak_idx, "flood_probability"]
    else:
        peak_level, peak_prob = "Low", 0.0

    c1, c2 = st.columns(2)
    with c1:
        lang = st.selectbox("Language", list(MULTILINGUAL_TEMPLATES.keys()))
    with c2:
        tier = st.selectbox("Severity", RISK_ORDER, index=RISK_ORDER.index(peak_level))

    draft_msg = MULTILINGUAL_TEMPLATES[lang][tier].format(
        lga=loc["lga"], state=loc["state"], prob=f"{peak_prob:.0f}"
    )[:SMS_MAX_CHARS]

    message = st.text_area(
        f"2G SMS Preview ({len(draft_msg)}/{SMS_MAX_CHARS} chars)",
        value=draft_msg,
        max_chars=SMS_MAX_CHARS,
        height=95,
    )

    if not dispatcher_unlocked():
        return

    numbers_raw = st.text_input(
        "Recipient phone(s)",
        placeholder="08030000000, 08060000000",
    )
    parsed = [n for n in re.split(r"[,\n]", numbers_raw) if n.strip()]
    valid = list(dict.fromkeys([v for v in (normalise_ng_number(n) for n in parsed) if v]))
    invalid = [n.strip() for n in parsed if not normalise_ng_number(n)]

    if invalid:
        st.warning("Skipped invalid number(s): " + ", ".join(invalid))

    wait = SMS_COOLDOWN_SECONDS - (time.time() - st.session_state.get("last_send", 0))
    blocked = not valid or not message.strip() or len(valid) > SMS_MAX_RECIPIENTS or wait > 0
    confirm = st.checkbox(f"Confirm send to {len(valid)} recipient(s)")

    if st.button("Send SMS Alert", type="primary", disabled=blocked or not confirm, use_container_width=True):
        with st.spinner("Sending..."):
            ok, details = send_sms(valid, message.strip())
        st.session_state.last_send = time.time()
        if ok:
            st.success(f"Sent to {len(valid)} recipient(s).")
            with st.expander("Delivery log"):
                st.json(details)
        else:
            st.error(f"Failed: {details}")


# -----------------------------------------------------------------------------
# Main Entrypoint
# -----------------------------------------------------------------------------
def main():
    st.markdown(MINIMAL_CSS, unsafe_allow_html=True)

    # Top minimalist header
    st.markdown(
        """
        <div class="sentinel-top">
          <div class="sentinel-title">🌊 Project Sentinel</div>
          <div class="sentinel-loc">Nigerian Flood Early Warning</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Inline Location Selectors (mobile-friendly, no hidden sidebar required)
    col_s, col_l = st.columns(2)
    with col_s:
        state = st.selectbox("State", STATES, index=STATES.index("Kogi"))
    with col_l:
        lga_options = [item[0] for item in STATE_LGAS[state]]
        selected_lga = st.selectbox("LGA", lga_options)

    lat, lon, tier = next(
        (la, lo, tr) for lg, la, lo, tr in STATE_LGAS[state] if lg == selected_lga
    )
    loc = {"state": state, "lga": selected_lga, "lat": lat, "lon": lon, "tier": tier}

    # Optional subtle sidebar refresh
    with st.sidebar:
        st.markdown("**Project Sentinel**")
        if st.button("Refresh Live Data", use_container_width=True):
            fetch_observed_and_forecast.clear()
            run_lga_ml_forecast.clear()
            st.rerun()

    history_df = load_nema_history()
    with st.spinner("Updating forecast..."):
        wx = fetch_observed_and_forecast(lat, lon)
        try:
            ml_fc = run_lga_ml_forecast(state, selected_lga)
        except Exception as exc:
            st.warning(f"Forecast notice: {exc}")
            ml_fc = None

    # 2x2 Mobile-First KPI Grid
    if ml_fc is not None:
        today_row = ml_fc.iloc[0]
        peak_row = ml_fc.loc[ml_fc["flood_probability"].idxmax()]
        peak_lvl = peak_row["risk_level"]
        today_txt = f"{today_row['flood_probability']:.1f}% ({today_row['risk_level']})"
        peak_txt = f"{peak_row['flood_probability']:.1f}% ({peak_row['date'][5:]})"
        rain_txt = f"{peak_row['rain_7d_sum']:.1f} mm"
        soil_txt = f"{today_row['soil_moisture_latest']:.2f} m³/m³"
    else:
        peak_lvl = "Low"
        today_txt, peak_txt, rain_txt, soil_txt = "n/a", "n/a", "n/a", "n/a"

    r1c1, r1c2 = st.columns(2)
    r1c1.metric("Today's Risk", today_txt)
    r1c2.metric("7-Day Peak", peak_txt)

    r2c1, r2c2 = st.columns(2)
    r2c1.metric("7-Day Rain", rain_txt)
    r2c2.metric("Soil Moisture", soil_txt)

    basin_tag = " • High-risk river basin" if tier == 2 else ""
    dot_color = RISK_COLORS[peak_lvl]
    st.markdown(
        f"""
        <div class="action-line">
          <span class="status-dot" style="background:{dot_color};"></span>
          <strong>{peak_lvl} Risk{basin_tag}:</strong> {ACTIONS[peak_lvl]}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4 short tabs that fit cleanly across a single mobile row
    t1, t2, t3, t4 = st.tabs(["Forecast", "Telemetry", "Map", "Alerts"])
    with t1:
        tab_forecast(loc, ml_fc)
    with t2:
        tab_telemetry(loc, wx, history_df)
    with t3:
        tab_map(loc)
    with t4:
        tab_alerts(loc, ml_fc)

    with st.expander("About Project Sentinel"):
        st.caption(
            "**Lead Institution:** Federal College of Agriculture and Technology, Nabanje (TETFAIR 2027)\n\n"
            "**Team:** Sada Dansabo (Team Lead), Mus'ab Abdussamad Umar (Assistant Technical Lead), "
            "Umar Faruk Lawal (Business Development Lead)\n\n"
            "**Stack:** NEMA & UN OCHA flood archives, Open-Meteo telemetry, Soft-Voting Random Forest + "
            "Gradient Boosting ensemble, and Africa's Talking 2G SMS gateway."
        )


if __name__ == "__main__":
    main()
