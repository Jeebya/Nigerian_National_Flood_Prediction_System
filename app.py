"""
Project Sentinel: Nigerian Flood Predictive Intelligence System
Lead Institution: Federal College of Agriculture and Technology, Nabanje
"""

import hmac
import math
import os
import re
import time
from datetime import datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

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
    "Low": "#2E9E6A",
    "Moderate": "#E3A008",
    "High": "#E8590C",
    "Critical": "#C92A2A",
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

# -----------------------------------------------------------------------------
# Design tokens
# The look comes from the thing being measured: a river staff gauge. Every risk
# reading is drawn as a gauge that fills with water, so the page reads at a glance.
# -----------------------------------------------------------------------------
WAT = ZoneInfo("Africa/Lagos")
NEUTRAL = "#8FA9AB"
PLOT_FONT = dict(
    family="Atkinson Hyperlegible, Segoe UI, system-ui, sans-serif",
    color="#14292D",
    size=13,
)

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Bricolage+Grotesque:opsz,wght@12..96,500..800&display=swap');

:root {
  --river: #0B3A40;
  --mist: #EAF1EF;
  --paper: #F7FAF9;
  --ink: #14292D;
  --slate: #4F656A;
  --current: #1F7A8C;
  --current-deep: #16596A;
  --rule: rgba(11, 58, 64, 0.16);
  --display: 'Bricolage Grotesque', 'Segoe UI', system-ui, sans-serif;
  --body: 'Atkinson Hyperlegible', 'Segoe UI', system-ui, sans-serif;
}

/* ---------- Page ---------- */
html, body, .stApp, [data-testid="stAppViewContainer"] { background: var(--mist); color-scheme: light; }
.stApp, .stApp p, .stApp label, .stApp input, .stApp textarea, .stApp button { font-family: var(--body); }
.stApp, .stApp p, .stApp label { color: var(--ink); }
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container, [data-testid="stMainBlockContainer"] {
  max-width: 900px;
  padding: 1rem 1rem 3rem;
}
:focus-visible { outline: 3px solid var(--current); outline-offset: 2px; }

/* ---------- Top bar ---------- */
.topbar {
  display: flex; align-items: center; justify-content: space-between;
  flex-wrap: wrap; gap: 0.25rem 1rem; padding: 0.35rem 0 1rem;
}
.brand {
  display: flex; align-items: center; gap: 0.6rem;
  font-family: var(--display); font-weight: 700; font-size: 1.3rem;
  letter-spacing: -0.02em; color: var(--river);
}
.mark {
  position: relative; display: inline-block; flex: none;
  width: 14px; height: 26px; border: 2px solid var(--river);
  border-radius: 8px; overflow: hidden;
}
.mark i { position: absolute; left: 0; right: 0; bottom: 0; height: 58%; background: var(--current); }
.tagline { font-size: 0.92rem; color: var(--slate); }

/* ---------- Hero: the one bold moment ---------- */
.hero {
  display: grid; grid-template-columns: minmax(0, 1fr) 112px;
  column-gap: 1.6rem; row-gap: 0.85rem; grid-template-rows: auto auto auto 1fr;
  background: var(--river); color: #E8F2F0;
  border-radius: 26px; padding: 1.6rem 1.5rem 1.5rem 1.8rem;
  margin: 0.4rem 0 1.4rem;
}
.hero > * { grid-column: 1; min-width: 0; }
.hero-where { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; font-size: 1rem; color: #A9C7C6; }
.hero-chip {
  border: 1px solid rgba(232, 242, 240, 0.4); border-radius: 999px;
  padding: 0.05rem 0.65rem; font-size: 0.82rem; color: #E8F2F0;
}
.hero-headline {
  font-family: var(--display); font-weight: 700; color: #FFFFFF;
  font-size: clamp(1.9rem, 6.2vw, 2.9rem); line-height: 1.03; letter-spacing: -0.028em;
}
.hero-detail { font-size: 1.05rem; line-height: 1.5; color: #CFE3E1; max-width: 34rem; }
.hero-action {
  align-self: end; border-left: 4px solid var(--risk); padding: 0.1rem 0 0.1rem 0.9rem;
  font-size: 1.02rem; line-height: 1.5; color: #FFFFFF; max-width: 36rem;
}
.hero-action b { display: block; font-family: var(--display); font-weight: 600; margin-bottom: 0.1rem; }
.hero-gauge { grid-column: 2; grid-row: 1 / span 4; align-self: start; display: flex; flex-direction: column; gap: 0.4rem; }
.hero-gauge-cap { font-size: 0.8rem; text-align: center; color: #A9C7C6; }

.gauge { --gh: 232px; display: flex; gap: 0.45rem; padding: 0.55rem 0; }
.gauge-scale { position: relative; flex: 0 0 1.8rem; height: var(--gh); font-size: 0.72rem; color: #A9C7C6; }
.gauge-scale span { position: absolute; right: 0; transform: translateY(50%); line-height: 1; }
.gauge-tube {
  position: relative; flex: 1; height: var(--gh); box-sizing: border-box; overflow: hidden;
  border: 1.5px solid rgba(232, 242, 240, 0.6); border-radius: 16px; background: rgba(255, 255, 255, 0.06);
}
.gauge-tube::after {
  content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: repeating-linear-gradient(to top, transparent 0, transparent calc(25% - 1px), rgba(232, 242, 240, 0.3) calc(25% - 1px), rgba(232, 242, 240, 0.3) 25%);
}
.gauge-water { position: absolute; left: 0; right: 0; bottom: 0; height: var(--p); background: var(--c); }
.gauge-water::before {
  content: ""; position: absolute; left: 0; right: 0; top: -6px; height: 7px; background: var(--c);
  -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='28' height='7' viewBox='0 0 28 7'%3E%3Cpath d='M0 7V4Q7 0 14 4T28 4V7Z' fill='black'/%3E%3C/svg%3E");
          mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='28' height='7' viewBox='0 0 28 7'%3E%3Cpath d='M0 7V4Q7 0 14 4T28 4V7Z' fill='black'/%3E%3C/svg%3E");
  -webkit-mask-repeat: repeat-x; mask-repeat: repeat-x;
  -webkit-mask-size: 28px 7px; mask-size: 28px 7px;
  -webkit-mask-position: left bottom; mask-position: left bottom;
}

@media (max-width: 560px) {
  .hero { grid-template-columns: minmax(0, 1fr) 84px; grid-template-rows: auto auto auto auto; column-gap: 1rem; padding: 1.25rem 1.1rem 1.25rem 1.25rem; border-radius: 22px; }
  .hero-gauge { grid-row: 1 / span 2; }
  .hero-detail, .hero-action { grid-column: 1 / -1; max-width: none; }
  .gauge { --gh: 150px; }
  .gauge-scale { flex-basis: 1.5rem; font-size: 0.66rem; }
}

/* ---------- Key figures: open ledger, no boxes ---------- */
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.9rem 1.5rem; margin: 0 0 0.6rem; }
.fact { border-top: 2px solid var(--river); padding-top: 0.55rem; min-width: 0; }
.fact dt { margin: 0; font-size: 0.88rem; color: var(--slate); }
.fact dd { margin: 0.1rem 0 0; font-family: var(--display); font-weight: 700; font-size: 1.75rem; line-height: 1.15; letter-spacing: -0.02em; color: var(--river); }
.fact dd small { margin-left: 0.2rem; font-family: var(--body); font-weight: 400; font-size: 0.88rem; letter-spacing: 0; color: var(--slate); }
.fact-note { display: flex; align-items: center; gap: 0.4rem; margin-top: 0.1rem; font-size: 0.88rem; color: var(--slate); }
.dot { display: inline-block; flex: none; width: 0.62rem; height: 0.62rem; border-radius: 50%; background: var(--c); }
.updated { font-size: 0.9rem; color: var(--slate); padding-top: 0.55rem; }

/* ---------- Section headings ---------- */
.section-title { margin: 0.9rem 0 0.1rem; font-family: var(--display); font-weight: 700; font-size: 1.2rem; letter-spacing: -0.01em; color: var(--river); }
.section-note { margin-bottom: 0.6rem; font-size: 0.95rem; color: var(--slate); }
.step { display: flex; align-items: center; gap: 0.7rem; margin: 1.2rem 0 0.4rem; font-family: var(--display); font-weight: 700; font-size: 1.2rem; color: var(--river); }
.step-n { display: inline-grid; place-items: center; flex: none; width: 1.8rem; height: 1.8rem; border-radius: 50%; background: var(--river); color: #FFFFFF; font-size: 0.95rem; }

/* ---------- Seven-day gauges ---------- */
.days { display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 0.6rem; margin: 0.5rem 0 0.9rem; }
.day { display: flex; flex-direction: column; align-items: center; gap: 0.35rem; text-align: center; min-width: 0; }
.day-when, .day-what { display: flex; flex-direction: column; align-items: center; gap: 0.1rem; }
.day-name { font-family: var(--display); font-weight: 700; font-size: 1rem; color: var(--river); }
.day-date { font-size: 0.8rem; color: var(--slate); }
.tube {
  position: relative; width: 100%; max-width: 58px; height: 170px; overflow: hidden;
  border: 1.5px solid var(--river); border-radius: 14px; background: var(--paper);
}
.tube::after {
  content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: repeating-linear-gradient(to top, transparent 0, transparent calc(25% - 1px), rgba(11, 58, 64, 0.24) calc(25% - 1px), rgba(11, 58, 64, 0.24) 25%);
}
.fill { position: absolute; left: 0; right: 0; bottom: 0; height: var(--p); background: var(--c); }
.day-pct { font-family: var(--display); font-weight: 700; font-size: 1.1rem; color: var(--ink); }
.day-level { display: flex; align-items: center; gap: 0.35rem; font-size: 0.82rem; color: var(--slate); }
.day-rain { font-size: 0.8rem; color: var(--slate); }
.day.is-today .day-name { color: var(--current-deep); }
.legend { display: flex; flex-wrap: wrap; gap: 0.3rem 1.1rem; margin: 0 0 0.9rem; font-size: 0.88rem; color: var(--slate); }
.legend span { display: inline-flex; align-items: center; gap: 0.4rem; }

@media (max-width: 560px) {
  .days { grid-template-columns: 1fr; gap: 0; }
  .day { display: grid; grid-template-columns: 4.3rem minmax(0, 1fr) 6.6rem; align-items: center; gap: 0.8rem; padding: 0.6rem 0; border-top: 1px solid var(--rule); text-align: left; }
  .day-when { align-items: flex-start; }
  .day-what { align-items: flex-start; }
  .tube { max-width: none; height: 18px; border-radius: 9px; }
  .tube::after { background-image: repeating-linear-gradient(to right, transparent 0, transparent calc(25% - 1px), rgba(11, 58, 64, 0.24) calc(25% - 1px), rgba(11, 58, 64, 0.24) 25%); }
  .fill { right: auto; top: 0; height: auto; width: var(--p); }
}

/* ---------- Ranked list (map tab) ---------- */
.rank { max-height: 380px; overflow: auto; border-top: 2px solid var(--river); }
.rank-row { display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr) 3.4rem; align-items: center; gap: 0.8rem; padding: 0.65rem 0.1rem; border-bottom: 1px solid var(--rule); }
.rank-name { font-weight: 700; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.rank-sub { display: flex; align-items: center; gap: 0.4rem; font-size: 0.84rem; color: var(--slate); }
.bar { height: 10px; border-radius: 5px; background: rgba(11, 58, 64, 0.1); overflow: hidden; }
.bar > i { display: block; height: 100%; width: var(--p); background: var(--c); border-radius: 5px; }
.rank-pct { text-align: right; font-family: var(--display); font-weight: 700; font-size: 1.05rem; }

/* ---------- SMS composer ---------- */
.meter { height: 6px; margin: 0.3rem 0 0.25rem; border-radius: 3px; background: rgba(11, 58, 64, 0.12); overflow: hidden; }
.meter > i { display: block; height: 100%; width: var(--p); background: var(--current); }
.meter-note { font-size: 0.88rem; color: var(--slate); }
.pills { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.3rem 0 0.7rem; }
.pill { border: 1px solid var(--rule); border-radius: 999px; background: var(--paper); padding: 0.15rem 0.75rem; font-size: 0.9rem; }

/* ---------- Streamlit widgets, restyled ---------- */
[data-testid="stWidgetLabel"] p { font-size: 0.9rem; font-weight: 700; color: var(--slate); }
[data-testid="stCaptionContainer"] { color: var(--slate); }
div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="textarea"] {
  background-color: var(--paper); border-color: var(--rule); border-radius: 12px;
}
div[data-baseweb="select"] > div { min-height: 48px; }
div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div { background-color: var(--paper); }
input, textarea { color: var(--ink); }
div[data-baseweb="select"] > div:focus-within, div[data-baseweb="input"]:focus-within, div[data-baseweb="textarea"]:focus-within {
  border-color: var(--current); box-shadow: 0 0 0 3px rgba(31, 122, 140, 0.25);
}
.stButton > button {
  min-height: 48px; border-radius: 12px; font-weight: 700;
  border: 1.5px solid var(--river); background: transparent; color: var(--river);
  transition: background 0.15s ease, color 0.15s ease;
}
.stButton > button:hover { background: var(--river); color: #FFFFFF; border-color: var(--river); }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
  background: var(--current-deep); border-color: var(--current-deep); color: #FFFFFF;
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover { background: var(--river); border-color: var(--river); }
.stButton > button:disabled { opacity: 0.45; }
div[data-baseweb="tab-list"] { gap: 0.25rem; border-bottom: 1px solid var(--rule); }
button[data-baseweb="tab"] { padding: 0.65rem 0.95rem; }
button[data-baseweb="tab"] p { font-family: var(--display); font-weight: 600; font-size: 1.02rem; color: var(--slate); }
button[data-baseweb="tab"][aria-selected="true"] p { color: var(--river); }
div[data-baseweb="tab-highlight"] { background-color: var(--current); height: 3px; }
div[data-baseweb="tab-border"] { background-color: transparent; }
div[data-baseweb="tab-panel"] { padding-top: 1rem; }
[data-testid="stExpander"] { border: 1px solid var(--rule); border-radius: 14px; background: transparent; }
[data-testid="stExpander"] summary p { font-weight: 700; color: var(--river); }
.about { font-size: 0.95rem; line-height: 1.6; color: var(--slate); }
.about b { color: var(--ink); }

@media (prefers-reduced-motion: no-preference) {
  @keyframes rise-y { from { height: 0; } }
  @keyframes rise-x { from { width: 0; } }
  .gauge-water { animation: rise-y 1.1s cubic-bezier(0.2, 0.7, 0.2, 1) both; }
  .fill { animation: rise-y 0.9s cubic-bezier(0.2, 0.7, 0.2, 1) both; animation-delay: calc(var(--i, 0) * 70ms); }
}
@media (prefers-reduced-motion: no-preference) and (max-width: 560px) {
  .fill { animation-name: rise-x; }
}
</style>
"""


# -----------------------------------------------------------------------------
# HTML helpers
# -----------------------------------------------------------------------------
def h(markup: str) -> str:
    """Flatten indented HTML so Markdown never mistakes it for a code block."""
    return "\n".join(line.strip() for line in markup.strip().splitlines() if line.strip())


def parse_day(value):
    try:
        ts = pd.to_datetime(value)
        return None if pd.isna(ts) else ts
    except (ValueError, TypeError):
        return None


def day_label(ts) -> str:
    return f"{ts:%a} {ts.day} {ts:%b}"


def level_dot(level: str) -> str:
    return f'<i class="dot" style="--c:{RISK_COLORS.get(level, NEUTRAL)}"></i>'


def section_html(title: str, note: str = "") -> str:
    note_html = f'<div class="section-note">{escape(note)}</div>' if note else ""
    return h(f'<div class="section-title" role="heading" aria-level="3">{escape(title)}</div>{note_html}')


def step_html(number: int, title: str) -> str:
    return h(f'<div class="step"><span class="step-n">{number}</span><span>{escape(title)}</span></div>')


def topbar_html() -> str:
    return h(
        """
        <div class="topbar">
          <div class="brand"><span class="mark" aria-hidden="true"><i></i></span>Project Sentinel</div>
          <div class="tagline">Flood early warning for Nigerian farming communities</div>
        </div>
        """
    )


def gauge_html(pct, color: str, label: str) -> str:
    level = 0.0 if pct is None else max(0.0, min(100.0, float(pct)))
    ticks = "".join(f'<span style="bottom:{v}%">{v}</span>' for v in (0, 25, 50, 75, 100))
    water = '<div class="gauge-water"></div>' if pct is not None else ""
    return (
        f'<div class="gauge" role="img" aria-label="{escape(label)}" style="--p:{level:.1f}%;--c:{color}">'
        f'<div class="gauge-scale" aria-hidden="true">{ticks}</div>'
        f'<div class="gauge-tube">{water}</div></div>'
    )


def hero_html(loc: dict, ml_fc) -> str:
    where = escape(f"{loc['lga']}, {loc['state']}")
    chip = '<span class="hero-chip">High-risk river basin</span>' if loc["tier"] == 2 else ""

    if ml_fc is None:
        color, pct = NEUTRAL, None
        headline = "Forecast unavailable"
        detail = (
            f"The flood model could not produce a forecast for {escape(loc['lga'])}. "
            "Use Refresh data below, or try again shortly."
        )
        action = "Until the forecast returns, watch local river levels and follow official NEMA or SEMA advisories."
        aria, caption = "No forecast available", "No forecast"
    else:
        today = ml_fc.iloc[0]
        peak = ml_fc.loc[ml_fc["flood_probability"].idxmax()]
        level = peak["risk_level"]
        color = RISK_COLORS.get(level, NEUTRAL)
        pct = float(peak["flood_probability"])
        peak_ts = parse_day(peak["date"])
        peak_day = day_label(peak_ts) if peak_ts is not None else escape(str(peak["date"]))
        headline = f"{escape(level)} flood risk this week"
        detail = (
            f"The highest chance is {pct:.0f}% on {peak_day}. "
            f"Today it is {float(today['flood_probability']):.0f}%."
        )
        action = escape(ACTIONS.get(level, ""))
        aria, caption = f"Peak flood chance this week: {pct:.0f} percent", "Peak chance this week (%)"

    return h(
        f"""
        <div class="hero" style="--risk:{color}">
          <div class="hero-where"><span>{where}</span>{chip}</div>
          <div class="hero-headline" role="heading" aria-level="2">{headline}</div>
          <div class="hero-detail">{detail}</div>
          <div class="hero-action"><b>What to do</b>{action}</div>
          <div class="hero-gauge">{gauge_html(pct, color, aria)}<div class="hero-gauge-cap">{caption}</div></div>
        </div>
        """
    )


def fact_html(label: str, value: str, unit: str = "", note_html: str = "") -> str:
    unit_html = f"<small>{escape(unit)}</small>" if unit else ""
    note = f'<div class="fact-note">{note_html}</div>' if note_html else ""
    return f'<div class="fact"><dt>{escape(label)}</dt><dd>{escape(value)}{unit_html}</dd>{note}</div>'


def facts_html(ml_fc) -> str:
    if ml_fc is None:
        cells = [
            fact_html("Today", "n/a"),
            fact_html("Peak this week", "n/a"),
            fact_html("Rain, 7 days", "n/a"),
            fact_html("Soil moisture", "n/a"),
        ]
    else:
        today = ml_fc.iloc[0]
        peak = ml_fc.loc[ml_fc["flood_probability"].idxmax()]
        peak_ts = parse_day(peak["date"])
        peak_when = day_label(peak_ts) if peak_ts is not None else str(peak["date"])
        cells = [
            fact_html("Today", f"{today['flood_probability']:.1f}", "%", f"{level_dot(today['risk_level'])}{escape(today['risk_level'])}"),
            fact_html("Peak this week", f"{peak['flood_probability']:.1f}", "%", f"{level_dot(peak['risk_level'])}{escape(peak_when)}"),
            fact_html("Rain, 7 days", f"{peak['rain_7d_sum']:.1f}", "mm", "7-day total at the peak"),
            fact_html("Soil moisture", f"{today['soil_moisture_latest']:.2f}", "m³/m³", "Latest reading"),
        ]
    return h(f'<dl class="facts">{"".join(cells)}</dl>')


def legend_html() -> str:
    items = "".join(f"<span>{level_dot(lvl)}{lvl}</span>" for lvl in RISK_ORDER)
    return f'<div class="legend">{items}</div>'


def days_html(ml_fc) -> str:
    cells = []
    for i, row in enumerate(ml_fc.to_dict("records")):
        prob = float(row["flood_probability"])
        level = row["risk_level"]
        color = RISK_COLORS.get(level, NEUTRAL)
        ts = parse_day(row["date"])
        name = "Today" if i == 0 else (f"{ts:%a}" if ts is not None else "")
        date = f"{ts.day} {ts:%b}" if ts is not None else str(row["date"])
        rain = row.get("rain_1d")
        rain_txt = f"{float(rain):.1f} mm" if rain is not None and pd.notna(rain) else "no data"
        aria = escape(f"{name} {date}: {prob:.0f} percent, {level} risk")
        today_cls = " is-today" if i == 0 else ""
        cells.append(
            f'<div class="day{today_cls}" style="--p:{max(0.0, min(100.0, prob)):.0f}%;--c:{color};--i:{i}">'
            f'<div class="day-when"><span class="day-name">{escape(name)}</span><span class="day-date">{escape(date)}</span></div>'
            f'<div class="tube" role="img" aria-label="{aria}"><div class="fill"></div></div>'
            f'<div class="day-what"><span class="day-pct">{prob:.0f}%</span>'
            f'<span class="day-level">{level_dot(level)}{escape(str(level))}</span>'
            f'<span class="day-rain">{rain_txt}</span></div></div>'
        )
    return f'<div class="days">{"".join(cells)}</div>'


def rank_html(map_df) -> str:
    rows = []
    for r in map_df.sort_values("Risk (%)", ascending=False).to_dict("records"):
        prob = float(r["Risk (%)"])
        level = r["Level"]
        color = RISK_COLORS.get(level, NEUTRAL)
        ts = parse_day(r["Peak Date"]) if r["Peak Date"] != "Prior" else None
        sub = f"{level}, peak {day_label(ts)}" if ts is not None else f"{level}, estimated from past floods"
        rows.append(
            f'<div class="rank-row" style="--p:{max(0.0, min(100.0, prob)):.0f}%;--c:{color}">'
            f'<div><div class="rank-name">{escape(str(r["LGA"]))}</div>'
            f'<div class="rank-sub">{level_dot(level)}{escape(sub)}</div></div>'
            f'<div class="bar" aria-hidden="true"><i></i></div>'
            f'<div class="rank-pct">{prob:.0f}%</div></div>'
        )
    return f'<div class="rank">{"".join(rows)}</div>'


def meter_html(used: int, limit: int) -> str:
    share = min(100.0, 100.0 * used / limit) if limit else 0.0
    color = "var(--current)" if used < limit else RISK_COLORS["High"]
    note = f"{used} of {limit} characters" + (" (limit reached)" if used >= limit else "")
    return h(
        f'<div class="meter" style="--p:{share:.0f}%"><i style="background:{color}"></i></div>'
        f'<div class="meter-note">{note}</div>'
    )


def style_bars(fig, height: int):
    fig.update_layout(
        height=height,
        font=PLOT_FONT,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        dragmode=False,
        hoverlabel=dict(font=PLOT_FONT, bgcolor="#FFFFFF"),
    )
    fig.update_xaxes(showgrid=False, linecolor="rgba(11,58,64,0.35)", ticks="outside", tickcolor="rgba(11,58,64,0.35)", fixedrange=True)
    fig.update_yaxes(gridcolor="rgba(11,58,64,0.10)", zeroline=False, fixedrange=True)
    return fig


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


@st.cache_data(ttl=7200, show_spinner=False)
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
        "fetched_at": datetime.now(WAT),
    }



# -----------------------------------------------------------------------------
# Open-Meteo Rate-Limit Shield (Cache + Backoff + Stale Fallback for Render)
# -----------------------------------------------------------------------------
import hashlib
import json
import random

OPEN_METEO_CACHE_PATH = Path("/tmp/sentinel_open_meteo_cache.json")
OPEN_METEO_FRESH_TTL = 10800   # 3 hours fresh cache
OPEN_METEO_STALE_TTL = 86400   # 24 hours stale-if-error fallback
_ORIG_REQUESTS_GET = requests.get
_OPEN_METEO_COOLDOWN_UNTIL = 0.0


def _load_om_cache() -> dict:
    try:
        if OPEN_METEO_CACHE_PATH.exists():
            return json.loads(OPEN_METEO_CACHE_PATH.read_text())
    except Exception:
        pass
    return {}


def _save_om_cache(cache: dict) -> None:
    try:
        if len(cache) > 400:
            newest = sorted(cache.items(), key=lambda kv: kv[1].get("ts", 0), reverse=True)[:250]
            cache = dict(newest)
        OPEN_METEO_CACHE_PATH.write_text(json.dumps(cache))
    except Exception:
        pass


class _CachedJSONResponse:
    def __init__(self, payload: dict, url: str):
        self.status_code = 200
        self.url = url
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


def _resilient_requests_get(url, params=None, **kwargs):
    global _OPEN_METEO_COOLDOWN_UNTIL
    if "api.open-meteo.com" not in str(url):
        return _ORIG_REQUESTS_GET(url, params=params, **kwargs)

    norm_params = sorted((str(k), str(v)) for k, v in (params or {}).items())
    cache_key = hashlib.sha256(f"{url}|{norm_params}".encode()).hexdigest()
    now = time.time()
    cache = _load_om_cache()
    entry = cache.get(cache_key)

    if entry and (now - entry.get("ts", 0)) < OPEN_METEO_FRESH_TTL:
        return _CachedJSONResponse(entry["data"], str(url))

    if now < _OPEN_METEO_COOLDOWN_UNTIL:
        if entry and (now - entry.get("ts", 0)) < OPEN_METEO_STALE_TTL:
            return _CachedJSONResponse(entry["data"], str(url))
        resp = requests.Response()
        resp.status_code = 429
        resp.url = str(url)
        raise requests.HTTPError("429 Client Error: Open-Meteo shared-IP cooldown active", response=resp)

    last_exc = None
    for attempt in range(3):
        try:
            resp = _ORIG_REQUESTS_GET(url, params=params, **kwargs)
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                wait_s = min(float(retry_after), 4.0) if retry_after and retry_after.isdigit() else (0.8 * (2 ** attempt) + random.uniform(0.1, 0.4))
                last_exc = requests.HTTPError(f"429 Client Error: Too Many Requests for url: {resp.url}", response=resp)
                if attempt < 2:
                    time.sleep(wait_s)
                    continue
                _OPEN_METEO_COOLDOWN_UNTIL = time.time() + 90.0
                break
            resp.raise_for_status()
            data = resp.json()
            cache[cache_key] = {"ts": time.time(), "data": data}
            _save_om_cache(cache)
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if getattr(getattr(exc, "response", None), "status_code", None) == 429:
                _OPEN_METEO_COOLDOWN_UNTIL = time.time() + 90.0
            if attempt < 2:
                time.sleep(0.7 * (2 ** attempt))

    if entry and (now - entry.get("ts", 0)) < OPEN_METEO_STALE_TTL:
        return _CachedJSONResponse(entry["data"], str(url))
    raise last_exc


requests.get = _resilient_requests_get


def _seasonal_baseline_forecast(state: str, lga: str) -> pd.DataFrame:
    """Climatological + NIHSA-tier fallback when Open-Meteo rate-limits a shared cloud IP."""
    tier = 1
    for lg, _la, _lo, tr in STATE_LGAS.get(state, []):
        if lg == lga:
            tier = tr
            break

    now_wat = datetime.now(WAT)
    month = now_wat.month
    # Nigerian hydrological seasonality: peak Aug-Oct, shoulder May-Jul & Nov, dry Dec-Apr
    if month in (8, 9, 10):
        base_prob = 54.0 if tier == 2 else 28.0
        daily_rain = 18.5 if tier == 2 else 11.0
        soil = 0.38 if tier == 2 else 0.29
    elif month in (5, 6, 7, 11):
        base_prob = 26.0 if tier == 2 else 12.0
        daily_rain = 8.0 if tier == 2 else 4.5
        soil = 0.26 if tier == 2 else 0.20
    else:
        base_prob = 4.5 if tier == 2 else 1.5
        daily_rain = 0.0
        soil = 0.14 if tier == 2 else 0.09

    dates = pd.date_range(now_wat.strftime("%Y-%m-%d"), periods=7, freq="D")
    rows = []
    for i, d in enumerate(dates):
        prob = round(max(0.5, min(95.0, base_prob + (i % 3 - 1) * (1.5 if month in (12, 1, 2, 3, 4) else 4.0))), 1)
        lvl = "Critical" if prob >= 75 else ("High" if prob >= 50 else ("Moderate" if prob >= 25 else "Low"))
        rows.append({
            "date": d.strftime("%Y-%m-%d"),
            "rain_1d": round(daily_rain, 1),
            "rain_7d_sum": round(daily_rain * 7.0, 1),
            "soil_moisture_latest": round(soil, 2),
            "flood_probability": prob,
            "risk_level": lvl,
            "is_baseline": True,
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=7200, show_spinner=False)
def run_lga_ml_forecast(state: str, lga: str) -> pd.DataFrame:
    try:
        df = get_ml_engine().predict_7day_lga_risk(state, lga)
        df["is_baseline"] = False
        return df
    except Exception:
        return _seasonal_baseline_forecast(state, lga)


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
# Tab Views
# -----------------------------------------------------------------------------
def tab_forecast(loc, ml_fc):
    if ml_fc is None:
        st.warning("Forecast temporarily unavailable.")
        return

    st.markdown(
        section_html(
            "Chance of flooding, day by day",
            f"Each gauge shows how likely flooding is in {loc['lga']} on that day.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(h(days_html(ml_fc) + legend_html()), unsafe_allow_html=True)

    with st.expander("See the daily numbers"):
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
            f"Random Forest and Gradient Boosting ensemble. 5-fold ROC-AUC {metrics.get('roc_auc', 0):.3f}, "
            f"F1 {metrics.get('f1_score', 0):.3f}, from {metrics.get('samples_total', 0)} training windows."
        )


def tab_telemetry(loc, wx, history_df):
    st.markdown(
        section_html("Rainfall, past 7 days and next 7 days", "Grey bars are measured rain. Blue bars are forecast rain."),
        unsafe_allow_html=True,
    )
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
            color_discrete_map={"Observed": "#9FB6BA", "Forecast": "#1F7A8C"},
            labels={"date": "", "rain_mm": "Rain (mm)", "Period": ""},
        )
        fig.update_traces(hovertemplate="%{x|%a %d %b}<br>%{y:.1f} mm<extra></extra>")
        style_bars(fig, 270)
        fig.update_layout(
            margin=dict(t=10, b=10, l=0, r=0),
            legend=dict(orientation="h", y=1.14, x=0, title_text=""),
            bargap=0.25,
        )
        fig.update_xaxes(tickformat="%d %b", dtick=2 * 86400000)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption(f"Source: Open-Meteo. Updated {wx['fetched_at']:%H:%M} WAT.")

    state_hist = history_df[history_df["state"].str.lower() == loc["state"].lower()].copy()
    st.markdown(section_html(f"Past floods in {loc['state']}"), unsafe_allow_html=True)
    if state_hist.empty:
        st.caption(f"No recorded events for {loc['state']} in the NEMA/UN OCHA subset.")
        return

    affected = pd.to_numeric(state_hist["affected_pop"], errors="coerce").fillna(0)
    st.caption(
        f"{len(state_hist)} recorded events, affecting {int(affected.sum()):,} people in total."
    )
    disp = pd.DataFrame({
        "Date": state_hist["event_date"].dt.strftime("%Y-%m-%d"),
        "LGA": state_hist["lga"],
        "Affected": affected.astype(int),
    })
    column_config = {}
    if hasattr(st, "column_config"):
        column_config["Affected"] = st.column_config.ProgressColumn(
            "People affected", format="%d", min_value=0, max_value=max(int(affected.max()), 1)
        )
    st.dataframe(disp, use_container_width=True, hide_index=True, column_config=column_config)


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

    st.markdown(
        section_html(
            f"Where flooding is most likely in {loc['state']}",
            "Larger dots mean a higher chance at each LGA's peak day this week.",
        ),
        unsafe_allow_html=True,
    )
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
        height=340,
        center={"lat": loc["lat"], "lon": loc["lon"]},
        **{style_key: "carto-positron"},
    )
    fig.update_traces(marker=dict(opacity=0.88))
    fig.update_layout(
        font=PLOT_FONT,
        margin=dict(r=0, t=0, l=0, b=0),
        legend=dict(
            orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01,
            bgcolor="rgba(247,250,249,0.9)", title_text="",
        ),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown(rank_html(map_df), unsafe_allow_html=True)


def tab_alerts(loc, ml_fc):
    if ml_fc is not None:
        peak_idx = ml_fc["flood_probability"].idxmax()
        peak_level = ml_fc.loc[peak_idx, "risk_level"]
        peak_prob = ml_fc.loc[peak_idx, "flood_probability"]
    else:
        peak_level, peak_prob = "Low", 0.0

    st.markdown(step_html(1, "Write the message"), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        lang = st.selectbox("Language", list(MULTILINGUAL_TEMPLATES.keys()))
    with c2:
        tier = st.selectbox("Severity", RISK_ORDER, index=RISK_ORDER.index(peak_level))

    full_msg = MULTILINGUAL_TEMPLATES[lang][tier].format(
        lga=loc["lga"], state=loc["state"], prob=f"{peak_prob:.0f}"
    )
    draft_msg = full_msg[:SMS_MAX_CHARS]
    if len(full_msg) > SMS_MAX_CHARS:
        st.warning(
            f"This template is {len(full_msg)} characters, so it was cut to {SMS_MAX_CHARS} to fit one SMS. "
            "Check how the message ends before you send it."
        )

    message = st.text_area(
        "Message (you can edit it)",
        value=draft_msg,
        max_chars=SMS_MAX_CHARS,
        height=110,
    )
    st.markdown(meter_html(len(message), SMS_MAX_CHARS), unsafe_allow_html=True)

    st.markdown(step_html(2, "Send it to people"), unsafe_allow_html=True)
    if not dispatcher_unlocked():
        return

    numbers_raw = st.text_input(
        "Recipient phone numbers",
        placeholder="08030000000, 08060000000",
    )
    parsed = [n for n in re.split(r"[,\n]", numbers_raw) if n.strip()]
    valid = list(dict.fromkeys([v for v in (normalise_ng_number(n) for n in parsed) if v]))
    invalid = [n.strip() for n in parsed if not normalise_ng_number(n)]

    if valid:
        pills = "".join(f'<span class="pill">{escape(v)}</span>' for v in valid)
        st.markdown(f'<div class="pills">{pills}</div>', unsafe_allow_html=True)
    if invalid:
        st.warning("Skipped invalid number(s): " + ", ".join(invalid))
    if len(valid) > SMS_MAX_RECIPIENTS:
        st.warning(f"You can send to at most {SMS_MAX_RECIPIENTS} numbers at a time.")

    wait = SMS_COOLDOWN_SECONDS - (time.time() - st.session_state.get("last_send", 0))
    if wait > 0:
        st.caption(f"You can send the next alert in {math.ceil(wait)} seconds.")
    blocked = not valid or not message.strip() or len(valid) > SMS_MAX_RECIPIENTS or wait > 0
    confirm = st.checkbox(f"Confirm send to {len(valid)} recipient(s)")

    if st.button("Send SMS alert", type="primary", disabled=blocked or not confirm, use_container_width=True):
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
    st.markdown(APP_CSS, unsafe_allow_html=True)
    st.markdown(topbar_html(), unsafe_allow_html=True)

    col_s, col_l = st.columns(2)
    with col_s:
        state = st.selectbox("State", STATES, index=STATES.index("Kogi") if "Kogi" in STATES else 0)
    with col_l:
        lga_options = [item[0] for item in STATE_LGAS[state]]
        selected_lga = st.selectbox("Local government area (LGA)", lga_options)

    lat, lon, tier = next(
        (la, lo, tr) for lg, la, lo, tr in STATE_LGAS[state] if lg == selected_lga
    )
    loc = {"state": state, "lga": selected_lga, "lat": lat, "lon": lon, "tier": tier}

    history_df = load_nema_history()
    with st.spinner("Updating forecast..."):
        wx = fetch_observed_and_forecast(lat, lon)
        try:
            ml_fc = run_lga_ml_forecast(state, selected_lga)
        except Exception as exc:
            st.warning(f"Forecast notice: {exc}")
            ml_fc = None

    st.markdown(hero_html(loc, ml_fc), unsafe_allow_html=True)
    st.markdown(facts_html(ml_fc), unsafe_allow_html=True)

    note_col, btn_col = st.columns([3, 2])
    with note_col:
        is_base = bool(ml_fc is not None and "is_baseline" in ml_fc.columns and ml_fc["is_baseline"].any())
        if wx and not is_base:
            updated = f"Rain data updated {wx['fetched_at']:%H:%M} WAT."
        elif is_base:
            updated = "Showing seasonal river-basin baseline (Open-Meteo shared IP rate-limited; auto-retries shortly)."
        else:
            updated = "Live rain data is temporarily rate-limited."
        st.markdown(f'<div class="updated">{updated}</div>', unsafe_allow_html=True)
    with btn_col:
        if st.button("Refresh data", use_container_width=True):
            global _OPEN_METEO_COOLDOWN_UNTIL
            _OPEN_METEO_COOLDOWN_UNTIL = 0.0
            try:
                OPEN_METEO_CACHE_PATH.unlink(missing_ok=True)
            except Exception:
                pass
            fetch_observed_and_forecast.clear()
            run_lga_ml_forecast.clear()
            st.rerun()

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
        st.markdown(
            '<div class="about">'
            "<b>Lead institution:</b> Federal College of Agriculture and Technology, Nabanje (TETFAIR 2027)<br><br>"
            "<b>Team:</b> Sada Dansabo (Team Lead), Mus'ab Abdussamad Umar (Assistant Technical Lead), "
            "Umar Faruk Lawal (Business Development Lead)<br><br>"
            "<b>Stack:</b> NEMA and UN OCHA flood archives, Open-Meteo telemetry, a soft-voting Random Forest and "
            "Gradient Boosting ensemble, and the Africa's Talking 2G SMS gateway."
            "</div>",
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
