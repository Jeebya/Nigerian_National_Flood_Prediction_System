---
title: Nigerian National Flood Prediction System
emoji: 🌊
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.51.0
app_file: app.py
pinned: false
license: mit
---

# 🌊 Nigerian National Flood Prediction System (pilot)

A flood early-warning dashboard for Nigeria, developed as a TETFAIR project. Enter a NIPOST postcode or choose a state to see rainfall, soil moisture and a 7-day flood risk indicator for that location.

## What works today

- **Live rainfall and soil moisture.** The past 7 days and the next 7 days for any location in Nigeria, from the Open-Meteo forecast API.
- **Location by postcode or state.** All 36 states and the FCT (at the state capital), plus a growing list of NIPOST postcode prefixes.
- **Rule-based risk indicator.** Low, Medium or High from daily rainfall (25 mm and 65 mm thresholds), raised one level when topsoil is saturated. These are pilot thresholds to be calibrated with NiMet and NIHSA.
- **SMS dispatch** through Africa's Talking, protected by an operator password.

## In development

- A machine-learning flood model trained on NIHSA historical flood records, with a time-based backtest. Accuracy will be published once it has been tested.
- Real flood-zone mapping. The risk map currently shows clearly labelled demo zones.
- Alerts in Hausa, Yoruba, Igbo and Pidgin, reviewed by native speakers.

## Space secrets

| Secret | Purpose |
|---|---|
| `DISPATCH_PASSWORD` | Unlocks SMS sending. If not set, sending is switched off. |
| `AT_USERNAME` | Africa's Talking username (`sandbox` for testing). |
| `AT_API_KEY` | Africa's Talking API key. |
| `AT_SENDER_ID` | Optional approved sender ID. |

## Disclaimer

This is a research and demonstration system, not an official warning service. For official flood warnings, follow NEMA, NiMet and NIHSA.

## Technology

Streamlit, Pandas, NumPy, Plotly, Open-Meteo API, Africa's Talking.

## Support

- +2348067558709
- greentimeinvestmentlimited@gmail.com
- www.gtil.ng

Let's create a sustainable solution together with the power of green technology.
